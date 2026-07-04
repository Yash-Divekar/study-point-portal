"""
Comprehensive Pipeline Evaluation Script.

Runs the full pipeline on all test PDFs and generates detailed metrics.
"""

import sys
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from ingestion.pipeline import IngestionPipeline, IngestionConfig
from chunking.hierarchy import HierarchyBuilder
from chunking.semantic import SemanticChunker, ChunkingConfig
from evaluation.metrics import ChunkQualityMetrics
from evaluation.coherence_scorer import CoherenceScorer
from evaluation.boundary_detector import BoundaryDetector
from rlm.controller import RLMController
from rlm.types import RLMConfig
from rlm.losses import LossCalculator
from utils.logging import get_logger

logger = get_logger("Evaluator")


@dataclass
class DocumentMetrics:
    """Comprehensive metrics for a single document."""
    filename: str
    pages: int = 0
    processing_time: float = 0.0
    
    # Block metrics
    total_blocks: int = 0
    title_blocks: int = 0
    text_blocks: int = 0
    list_blocks: int = 0
    table_blocks: int = 0
    figure_blocks: int = 0
    
    # Hierarchy metrics
    hierarchy_nodes: int = 0
    max_depth: int = 0
    sections: list = field(default_factory=list)
    
    # Chunk metrics
    initial_chunks: int = 0
    final_chunks: int = 0
    avg_chunk_size: float = 0.0
    min_chunk_size: int = 0
    max_chunk_size: int = 0
    chunk_titles: list = field(default_factory=list)
    
    # Quality metrics
    intra_chunk_coherence: float = 0.0
    inter_chunk_separation: float = 0.0
    size_cv: float = 0.0
    coverage_ratio: float = 0.0
    overall_score: float = 0.0
    
    # RLM metrics
    rlm_iterations: int = 0
    initial_loss: float = 0.0
    final_loss: float = 0.0
    loss_reduction: float = 0.0
    actions_taken: list = field(default_factory=list)
    
    # Coherence analysis
    global_coherence: float = 0.0
    mean_local_coherence: float = 0.0
    coherence_variance: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "pages": self.pages,
            "processing_time": round(self.processing_time, 2),
            "blocks": {
                "total": self.total_blocks,
                "title": self.title_blocks,
                "text": self.text_blocks,
                "list": self.list_blocks,
                "table": self.table_blocks,
                "figure": self.figure_blocks,
            },
            "hierarchy": {
                "nodes": self.hierarchy_nodes,
                "max_depth": self.max_depth,
                "sections": self.sections[:10],  # First 10
            },
            "chunks": {
                "initial": self.initial_chunks,
                "final": self.final_chunks,
                "avg_size": round(self.avg_chunk_size, 1),
                "min_size": self.min_chunk_size,
                "max_size": self.max_chunk_size,
                "titles": self.chunk_titles[:10],  # First 10
            },
            "quality": {
                "intra_coherence": round(self.intra_chunk_coherence, 4),
                "inter_separation": round(self.inter_chunk_separation, 4),
                "size_cv": round(self.size_cv, 4),
                "coverage": round(self.coverage_ratio, 4),
                "overall": round(self.overall_score, 4),
            },
            "rlm": {
                "iterations": self.rlm_iterations,
                "initial_loss": round(self.initial_loss, 4),
                "final_loss": round(self.final_loss, 4),
                "loss_reduction": round(self.loss_reduction, 4),
                "actions": self.actions_taken,
            },
            "coherence": {
                "global": round(self.global_coherence, 4),
                "mean_local": round(self.mean_local_coherence, 4),
                "variance": round(self.coherence_variance, 4),
            },
        }


def evaluate_document(pdf_path: str, skip_rlm: bool = False) -> DocumentMetrics:
    """Run full evaluation on a single document."""
    start_time = time.time()
    metrics = DocumentMetrics(filename=Path(pdf_path).name)
    
    try:
        # Stage 1: Ingestion
        logger.info(f"Processing: {pdf_path}")
        config = IngestionConfig(ocr_min_confidence=0.5)
        pipeline = IngestionPipeline(config)
        document, stats = pipeline.process(pdf_path)
        
        metrics.pages = stats.total_pages
        metrics.total_blocks = stats.total_blocks
        metrics.title_blocks = stats.blocks_by_type.get("title", 0)
        metrics.text_blocks = stats.blocks_by_type.get("text", 0)
        metrics.list_blocks = stats.blocks_by_type.get("list", 0)
        metrics.table_blocks = stats.blocks_by_type.get("table", 0)
        metrics.figure_blocks = stats.blocks_by_type.get("figure", 0)
        
        if not document.blocks:
            logger.warning(f"No blocks extracted from {pdf_path}")
            return metrics
        
        # Stage 2: Hierarchy
        hierarchy_builder = HierarchyBuilder()
        hierarchy_builder.build(document.doc_id, document.blocks)
        nodes = hierarchy_builder.get_nodes()
        
        metrics.hierarchy_nodes = len(nodes)
        if nodes:
            depths = [n.level for n in nodes]
            metrics.max_depth = max(depths) if depths else 0
            metrics.sections = [n.title for n in nodes if n.level <= 2][:20]
        
        # Stage 3: Semantic Chunking
        chunking_config = ChunkingConfig(
            min_chunk_size=150,
            max_chunk_size=1200,
            target_chunk_size=500,
        )
        chunker = SemanticChunker(config=chunking_config)
        chunks = chunker.chunk(document.doc_id, document.blocks)
        
        metrics.initial_chunks = len(chunks)
        
        if chunks:
            sizes = [len(c.text) for c in chunks]
            metrics.avg_chunk_size = sum(sizes) / len(sizes)
            metrics.min_chunk_size = min(sizes)
            metrics.max_chunk_size = max(sizes)
            metrics.chunk_titles = [c.title for c in chunks][:20]
        
        # Stage 4: RLM Refinement (optional)
        if not skip_rlm and chunks:
            rlm_config = RLMConfig(max_iterations=5)
            controller = RLMController(config=rlm_config)
            
            refined_chunks, history = controller.refine(document.doc_id, chunks)
            
            metrics.final_chunks = len(refined_chunks)
            metrics.rlm_iterations = history.total_iterations
            metrics.initial_loss = history.initial_loss
            metrics.final_loss = history.final_loss
            metrics.loss_reduction = history.initial_loss - history.final_loss
            metrics.actions_taken = [
                f"{r.action.name}" 
                for r in history.iterations[:10]
            ]
            chunks = refined_chunks
        else:
            metrics.final_chunks = len(chunks)
        
        # Stage 5: Quality Evaluation
        if chunks:
            quality_metrics = ChunkQualityMetrics()
            result = quality_metrics.evaluate(
                document.doc_id, chunks, 
                source_blocks=document.blocks
            )
            
            metrics.intra_chunk_coherence = result.intra_chunk_coherence
            metrics.inter_chunk_separation = result.inter_chunk_separation
            metrics.size_cv = result.size_coefficient_variation
            metrics.coverage_ratio = result.coverage_ratio
            metrics.overall_score = result.overall_score
        
        # Stage 6: Coherence Analysis
        if chunks:
            coherence_scorer = CoherenceScorer()
            
            all_text = " ".join(c.text for c in chunks)
            profile = coherence_scorer.analyze(all_text)
            
            metrics.global_coherence = profile.global_coherence
            metrics.mean_local_coherence = profile.mean_local
            metrics.coherence_variance = profile.variance
        
    except Exception as e:
        logger.error(f"Error processing {pdf_path}: {e}")
        import traceback
        traceback.print_exc()
    
    metrics.processing_time = time.time() - start_time
    return metrics


def run_batch_evaluation(pdf_dir: str, output_file: str = "evaluation_results.json"):
    """Run evaluation on all PDFs in a directory."""
    pdf_path = Path(pdf_dir)
    pdfs = list(pdf_path.glob("*.pdf"))
    
    logger.info(f"Found {len(pdfs)} PDFs in {pdf_dir}")
    
    all_metrics = []
    
    for pdf in pdfs:
        try:
            metrics = evaluate_document(str(pdf), skip_rlm=False)
            all_metrics.append(metrics.to_dict())
            
            # Print summary
            print(f"\n{'='*60}")
            print(f"📄 {metrics.filename}")
            print(f"{'='*60}")
            print(f"  Pages: {metrics.pages}")
            print(f"  Blocks: {metrics.total_blocks} (titles: {metrics.title_blocks}, text: {metrics.text_blocks})")
            print(f"  Hierarchy Nodes: {metrics.hierarchy_nodes}")
            print(f"  Sections: {', '.join(metrics.sections[:5])}")
            print(f"  Chunks: {metrics.initial_chunks} → {metrics.final_chunks}")
            print(f"  Avg Chunk Size: {metrics.avg_chunk_size:.0f} chars")
            print(f"  Quality Score: {metrics.overall_score:.2%}")
            print(f"  Coherence: {metrics.global_coherence:.2%}")
            print(f"  RLM: {metrics.rlm_iterations} iterations, loss {metrics.initial_loss:.4f} → {metrics.final_loss:.4f}")
            print(f"  Time: {metrics.processing_time:.1f}s")
            
        except Exception as e:
            logger.error(f"Failed to process {pdf}: {e}")
    
    # Save results
    output_path = Path(output_file)
    with open(output_path, "w") as f:
        json.dump({
            "evaluation_date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_documents": len(all_metrics),
            "documents": all_metrics,
            "summary": compute_summary(all_metrics),
        }, f, indent=2)
    
    print(f"\n✅ Results saved to {output_path}")
    return all_metrics


def compute_summary(metrics_list: list) -> dict:
    """Compute aggregate summary statistics."""
    if not metrics_list:
        return {}
    
    def avg(key, subkey=None):
        if subkey:
            values = [m[key][subkey] for m in metrics_list if m[key][subkey]]
        else:
            values = [m[key] for m in metrics_list if m[key]]
        return sum(values) / len(values) if values else 0
    
    return {
        "avg_pages": avg("pages"),
        "avg_blocks": avg("blocks", "total"),
        "avg_chunks": avg("chunks", "final"),
        "avg_quality": avg("quality", "overall"),
        "avg_coherence": avg("coherence", "global"),
        "total_processing_time": sum(m["processing_time"] for m in metrics_list),
    }


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Comprehensive Pipeline Evaluation")
    parser.add_argument("--pdf-dir", default="Testing_data/pdfs", help="Directory with PDFs")
    parser.add_argument("--output", default="evaluation_results.json", help="Output JSON file")
    parser.add_argument("--single", help="Evaluate a single PDF")
    
    args = parser.parse_args()
    
    if args.single:
        metrics = evaluate_document(args.single)
        print(json.dumps(metrics.to_dict(), indent=2))
    else:
        run_batch_evaluation(args.pdf_dir, args.output)
