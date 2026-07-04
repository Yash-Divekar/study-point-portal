"""
LMS Document Intelligence System - Main Entry Point.

Orchestrates the complete document processing pipeline:
1. PDF Ingestion (load, layout detect, OCR)
2. Hierarchy Construction  
3. Semantic Chunking
4. RLM Refinement
5. LLM View Generation
6. Storage and Evaluation

Usage:
    python main.py --pdf path/to/document.pdf
    python main.py --pdf document.pdf --evaluate
    python main.py --pdf document.pdf --skip-rlm

References:
    - Document Intelligence Architecture (Yang et al., 2024)
    - Layout-Aware Document Understanding (Xu et al., 2020)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from dataclasses import asdict

import yaml

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from ingestion.pipeline import IngestionPipeline, IngestionConfig
from chunking.hierarchy import HierarchyBuilder
from chunking.semantic import SemanticChunker, ChunkingConfig
from memory.store import DocumentStore
from memory.vector import VectorStore
from rlm.controller import RLMController
from rlm.types import RLMConfig
from rlm.losses import LossCalculator
from evaluation.metrics import ChunkQualityMetrics
from evaluation.coherence_scorer import CoherenceScorer
from llm.local_llm import LocalLLM
from llm.json_views import JSONViewGenerator
from utils.logging import get_logger

logger = get_logger("Main")


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Config file not found: {config_path}, using defaults")
        return {}
    
    with open(path, "r") as f:
        config = yaml.safe_load(f)
    
    logger.info(f"Loaded configuration from {config_path}")
    return config


def create_ingestion_config(config: dict) -> IngestionConfig:
    """Create ingestion config from YAML config."""
    pdf_config = config.get("pdf", {})
    ocr_config = config.get("ocr", {})
    layout_config = config.get("layout", {})
    
    return IngestionConfig(
        dpi=pdf_config.get("dpi", 150),
        max_pages=pdf_config.get("max_pages"),
        layout_confidence=layout_config.get("confidence_threshold", 0.5),
        ocr_language=ocr_config.get("language", "en"),
        ocr_min_confidence=ocr_config.get("min_confidence", 0.7),
        use_gpu=ocr_config.get("use_gpu", False),
    )


def create_chunking_config(config: dict) -> ChunkingConfig:
    """Create chunking config from YAML config."""
    chunk_config = config.get("chunking", {})
    
    return ChunkingConfig(
        model_name=chunk_config.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
        min_chunk_size=chunk_config.get("min_chunk_size", 200),
        max_chunk_size=chunk_config.get("max_chunk_size", 1000),
        target_chunk_size=chunk_config.get("target_chunk_size", 500),
        similarity_threshold=chunk_config.get("similarity_threshold", 0.65),
        window_size=chunk_config.get("window_size", 3),
        use_confidence_weighting=chunk_config.get("use_confidence_weighting", True),
        use_cross_chunk_contrastive=True,
        use_second_derivative=True,
    )


def create_rlm_config(config: dict) -> RLMConfig:
    """Create RLM config from YAML config."""
    rlm_config = config.get("rlm", {})
    action_thresholds = rlm_config.get("action_thresholds", {})
    
    return RLMConfig(
        max_iterations=rlm_config.get("max_iterations", 5),
        loss_threshold=rlm_config.get("loss_threshold", 0.25),
        convergence_epsilon=rlm_config.get("convergence_epsilon", 0.01),
        split_max_length=action_thresholds.get("split_max_length", 1200),
        split_min_coherence=action_thresholds.get("split_semantic_variance", 0.55),
        merge_min_similarity=action_thresholds.get("merge_similarity", 0.70),
        reembed_confidence_threshold=action_thresholds.get("reembed_confidence", 0.65),
    )


def process_document(
    pdf_path: str,
    config: dict,
    skip_rlm: bool = False,
    skip_llm: bool = False,
    evaluate: bool = False,
    output_dir: str = "output",
) -> dict:
    """
    Process a document through the full pipeline.
    
    Returns:
        Dictionary with processing results and statistics
    """
    start_time = time.time()
    results = {
        "input_file": pdf_path,
        "status": "started",
        "stages": {},
    }
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    storage_config = config.get("storage", {})
    db_path = storage_config.get("database_path", str(output_path / "documents.db"))
    vector_path = storage_config.get("vector_index_path", str(output_path / "vectors.index"))
    
    try:
        # Stage 1: Ingestion
        logger.info("=" * 60)
        logger.info("STAGE 1: Document Ingestion")
        logger.info("=" * 60)
        
        ingestion_config = create_ingestion_config(config)
        pipeline = IngestionPipeline(ingestion_config)
        
        document, ingestion_stats = pipeline.process(
            pdf_path,
            progress_callback=lambda cur, total: logger.info(f"  Page {cur}/{total}"),
        )
        
        results["stages"]["ingestion"] = ingestion_stats.to_dict()
        logger.info(f"Ingestion complete: {ingestion_stats.total_blocks} blocks extracted")
        
        # Stage 2: Hierarchy Construction
        logger.info("=" * 60)
        logger.info("STAGE 2: Hierarchy Construction")
        logger.info("=" * 60)
        
        hierarchy_builder = HierarchyBuilder()
        hierarchy = hierarchy_builder.build(document.doc_id, document.blocks)
        
        results["stages"]["hierarchy"] = {
            "node_count": len(hierarchy) if hierarchy else 0,
        }
        logger.info(f"Hierarchy built: {len(hierarchy) if hierarchy else 0} nodes")
        
        # Stage 3: Semantic Chunking
        logger.info("=" * 60)
        logger.info("STAGE 3: Semantic Chunking")
        logger.info("=" * 60)
        
        chunking_config = create_chunking_config(config)
        chunker = SemanticChunker(config=chunking_config)
        
        chunks = chunker.chunk(
            doc_id=document.doc_id,
            blocks=document.blocks,
        )
        
        results["stages"]["chunking"] = {
            "chunk_count": len(chunks),
            "avg_chunk_size": sum(len(c.text) for c in chunks) / len(chunks) if chunks else 0,
        }
        
        logger.info(f"Created {len(chunks)} semantic chunks")
        
        # Stage 4: RLM Refinement
        if not skip_rlm:
            logger.info("=" * 60)
            logger.info("STAGE 4: RLM Refinement")
            logger.info("=" * 60)
            
            rlm_config = create_rlm_config(config)
            loss_calculator = LossCalculator()
            
            controller = RLMController(
                loss_calculator=loss_calculator,
                config=rlm_config,
                embedding_fn=chunker.get_embedding,
            )
            
            chunks, rlm_history = controller.refine(
                doc_id=document.doc_id,
                chunks=chunks,
            )
            
            results["stages"]["rlm_refinement"] = rlm_history.to_dict()
            logger.info(f"RLM complete: {rlm_history.total_iterations} iterations, "
                       f"loss {rlm_history.initial_loss:.4f} -> {rlm_history.final_loss:.4f}")
        else:
            logger.info("Skipping RLM refinement (--skip-rlm)")
            results["stages"]["rlm_refinement"] = {"skipped": True}
        
        # Stage 5: Evaluation
        if evaluate:
            logger.info("=" * 60)
            logger.info("STAGE 5: Evaluation")
            logger.info("=" * 60)
            
            metrics = ChunkQualityMetrics()
            eval_result = metrics.evaluate(
                doc_id=document.doc_id,
                chunks=chunks,
                source_blocks=document.blocks,
            )
            
            results["stages"]["evaluation"] = eval_result.to_dict()
            logger.info(f"Evaluation: overall_score={eval_result.overall_score:.4f}")
        
        # Stage 6: LLM Views (optional)
        if not skip_llm:
            try:
                logger.info("=" * 60)
                logger.info("STAGE 6: LLM View Generation")
                logger.info("=" * 60)
                
                llm_config = config.get("llm", {})
                view_generator = JSONViewGenerator()
                
                # Generate views for first few chunks (demo)
                views_generated = 0
                for chunk in chunks[:3]:
                    try:
                        views = view_generator.generate_all_views(chunk.text)
                        chunk.metadata = chunk.metadata or {}
                        chunk.metadata["llm_views"] = views
                        views_generated += 1
                    except Exception as e:
                        logger.warning(f"View generation failed: {e}")
                        break
                
                results["stages"]["llm_views"] = {
                    "views_generated": views_generated,
                }
                logger.info(f"Generated LLM views for {views_generated} chunks")
            except Exception as e:
                logger.warning(f"LLM view generation skipped: {e}")
                results["stages"]["llm_views"] = {"skipped": True, "reason": str(e)}
        else:
            results["stages"]["llm_views"] = {"skipped": True}
        
        # Stage 7: Storage
        logger.info("=" * 60)
        logger.info("STAGE 7: Storage")
        logger.info("=" * 60)
        
        try:
            store = DocumentStore(db_path)
            store.save_document(document)
            store.save_chunks(chunks)
            
            # Save embeddings to vector store
            vector_store = VectorStore(vector_path)
            for chunk in chunks:
                if chunk.embedding:
                    vector_store.add(chunk.chunk_id, chunk.embedding)
            vector_store.save()
            
            results["stages"]["storage"] = {
                "database": db_path,
                "vector_index": vector_path,
                "chunks_stored": len(chunks),
            }
            logger.info(f"Stored {len(chunks)} chunks to {db_path}")
        except Exception as e:
            logger.error(f"Storage failed: {e}")
            results["stages"]["storage"] = {"error": str(e)}
        
        # Finalize
        total_time = time.time() - start_time
        results["status"] = "completed"
        results["total_time_seconds"] = round(total_time, 2)
        results["final_chunk_count"] = len(chunks)
        
        logger.info("=" * 60)
        logger.info(f"PIPELINE COMPLETE in {total_time:.2f}s")
        logger.info(f"Final: {len(chunks)} chunks")
        logger.info("=" * 60)
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        results["status"] = "failed"
        results["error"] = str(e)
        import traceback
        traceback.print_exc()
    
    return results


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="LMS Document Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python main.py --pdf test_document.pdf
    python main.py --pdf document.pdf --evaluate
    python main.py --pdf document.pdf --skip-rlm --skip-llm
    python main.py --pdf document.pdf --config custom_config.yaml
        """,
    )
    
    parser.add_argument(
        "--pdf",
        required=True,
        help="Path to PDF document to process",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to configuration file (default: config.yaml)",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Output directory (default: output)",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Run evaluation metrics after processing",
    )
    parser.add_argument(
        "--skip-rlm",
        action="store_true",
        help="Skip RLM refinement stage",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip LLM view generation stage",
    )
    parser.add_argument(
        "--json-output",
        help="Path to save results as JSON",
    )
    
    args = parser.parse_args()
    
    # Check if PDF exists
    if not Path(args.pdf).exists():
        logger.error(f"PDF file not found: {args.pdf}")
        sys.exit(1)
    
    # Load configuration
    config = load_config(args.config)
    
    # Process document
    results = process_document(
        pdf_path=args.pdf,
        config=config,
        skip_rlm=args.skip_rlm,
        skip_llm=args.skip_llm,
        evaluate=args.evaluate,
        output_dir=args.output,
    )
    
    # Save JSON output if requested
    if args.json_output:
        with open(args.json_output, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Results saved to {args.json_output}")
    
    # Print summary
    print("\n" + "=" * 60)
    print("PROCESSING SUMMARY")
    print("=" * 60)
    print(f"Status: {results['status']}")
    print(f"Chunks: {results.get('final_chunk_count', 'N/A')}")
    print(f"Time: {results.get('total_time_seconds', 'N/A')}s")
    
    if "evaluation" in results.get("stages", {}):
        eval_data = results["stages"]["evaluation"]
        print(f"Quality Score: {eval_data.get('overall_score', 'N/A')}")
    
    print("=" * 60)
    
    return 0 if results["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main())
