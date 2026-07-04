"""
Integration Tests.

End-to-end pipeline tests and cross-module integration.
"""

import pytest
import numpy as np


class TestChunkingToEvaluation:
    """Test chunking → evaluation flow."""
    
    def test_chunk_then_evaluate(self):
        """Test full chunk and evaluate flow."""
        from tests.fixtures import create_sample_blocks
        from chunking import SemanticChunker
        from evaluation import ChunkQualityMetrics
        
        blocks = create_sample_blocks(10)
        
        # Chunk
        chunker = SemanticChunker()
        chunks = chunker.chunk("test_doc", blocks)
        
        # Evaluate
        metrics = ChunkQualityMetrics()
        result = metrics.evaluate("test_doc", chunks, source_blocks=blocks)
        
        assert result.chunk_count > 0
        assert result.coverage_ratio > 0.5
        assert 0 <= result.overall_score <= 1
    
    def test_chunk_then_rlm_refine(self):
        """Test chunking → RLM refinement flow."""
        from tests.fixtures import create_sample_blocks
        from chunking import SemanticChunker
        from rlm import RLMController, RLMConfig
        
        blocks = create_sample_blocks(10)
        
        # Chunk
        chunker = SemanticChunker()
        chunks = chunker.chunk("test_doc", blocks)
        
        # Refine
        config = RLMConfig(max_iterations=2)
        controller = RLMController(config=config)
        refined, history = controller.refine("test_doc", chunks)
        
        assert history.initial_chunk_count > 0
        assert history.final_chunk_count > 0


class TestAblationIntegration:
    """Test ablation study integration."""
    
    def test_ablation_study_setup(self):
        """Test setting up ablation study."""
        from evaluation import AblationStudy, AblationComponent
        
        study = AblationStudy(
            output_dir="ablation_test",
            study_name="test_ablation",
        )
        
        study.setup_standard_ablations()
        
        # Should have baseline + minimal + individual ablations
        assert len(study.configs) >= 3
        assert "baseline" in study.configs
        assert "minimal" in study.configs
    
    def test_ablation_config_creation(self):
        """Test creating ablation configs."""
        from evaluation import AblationConfig, AblationComponent
        
        baseline = AblationConfig.baseline()
        assert baseline.semantic_chunking is True
        assert baseline.rlm_refinement is True
        
        ablated = AblationConfig.ablate(AblationComponent.RLM_REFINEMENT)
        assert ablated.rlm_refinement is False
        assert ablated.semantic_chunking is True  # Others unchanged


class TestCrossModuleConsistency:
    """Test consistency across modules."""
    
    def test_chunk_embedding_consistency(self):
        """Test that chunk embeddings are consistent."""
        from tests.fixtures import SAMPLE_LONG_TEXT
        from chunking import EmbeddingManager
        
        manager = EmbeddingManager()
        
        # Same text should give same embedding
        emb1 = manager.get_embedding("Test text")
        emb2 = manager.get_embedding("Test text")
        
        np.testing.assert_array_almost_equal(emb1, emb2)
    
    def test_loss_components_sum(self):
        """Test that loss components sum correctly."""
        from tests.fixtures import create_sample_chunks
        from rlm import LossCalculator, LossConfig
        
        config = LossConfig(weights={
            "coherence": 0.2,
            "separation": 0.2,
            "size_regularity": 0.2,
            "hierarchy": 0.2,
            "overlap": 0.2,
        })
        
        calculator = LossCalculator(config=config)
        chunks = create_sample_chunks(5)
        
        loss = calculator.calculate(chunks)
        
        # Total should be weighted sum
        expected = (
            0.2 * loss.coherence +
            0.2 * loss.separation +
            0.2 * loss.size_regularity +
            0.2 * loss.hierarchy +
            0.2 * loss.overlap
        )
        
        assert abs(loss.total - expected) < 0.001


class TestEdgeCases:
    """Test edge cases across modules."""
    
    def test_single_chunk(self):
        """Test handling of single chunk."""
        from tests.fixtures import create_sample_chunks
        from rlm import LossCalculator
        from evaluation import ChunkQualityMetrics
        
        chunks = create_sample_chunks(1)
        
        # Loss calculation
        calculator = LossCalculator()
        loss = calculator.calculate(chunks)
        assert loss.total >= 0
        
        # Evaluation
        metrics = ChunkQualityMetrics()
        result = metrics.evaluate("test", chunks)
        assert result.chunk_count == 1
    
    def test_very_short_text(self):
        """Test handling of very short text."""
        from evaluation import CoherenceScorer
        
        scorer = CoherenceScorer()
        profile = scorer.analyze("Hi.")
        
        # Should handle gracefully
        assert profile.sentence_count >= 0
    
    def test_empty_input_handling(self):
        """Test all modules handle empty input."""
        from chunking import SemanticChunker
        from rlm import RLMController, LossCalculator
        from evaluation import ChunkQualityMetrics
        
        # Chunking
        chunker = SemanticChunker()
        chunks = chunker.chunk("doc", [])
        assert len(chunks) == 0
        
        # RLM
        controller = RLMController()
        refined, history = controller.refine("doc", [])
        assert len(refined) == 0
        
        # Evaluation
        metrics = ChunkQualityMetrics()
        result = metrics.evaluate("doc", [])
        assert result.chunk_count == 0
        
        # Loss
        calculator = LossCalculator()
        loss = calculator.calculate([])
        assert loss.total == 0


class TestModuleImports:
    """Test that all modules import correctly."""
    
    def test_chunking_imports(self):
        """Test chunking module imports."""
        from chunking import (
            SemanticChunker,
            ChunkingConfig,
            EmbeddingManager,
            BoundaryDetector,
            ChunkQuality,
        )
        assert SemanticChunker is not None
    
    def test_evaluation_imports(self):
        """Test evaluation module imports."""
        from evaluation import (
            ChunkQualityMetrics,
            EvaluationResult,
            CoherenceScorer,
            BoundaryDetector,
            AblationStudy,
            AblationConfig,
        )
        assert ChunkQualityMetrics is not None
    
    def test_rlm_imports(self):
        """Test RLM module imports."""
        from rlm import (
            RLMController,
            LossCalculator,
            ActionExecutor,
            RLMAction,
            LossComponents,
        )
        assert RLMController is not None
