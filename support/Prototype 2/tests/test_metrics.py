"""
Tests for Evaluation Metrics.

Tests coherence, metrics, and boundary detection.
"""

import pytest
import numpy as np

from tests.fixtures import (
    create_sample_chunks,
    create_sample_blocks,
    SAMPLE_LONG_TEXT,
)


class TestChunkQualityMetrics:
    """Tests for ChunkQualityMetrics class."""
    
    def test_evaluate_basic(self):
        """Test basic evaluation."""
        from evaluation import ChunkQualityMetrics
        
        metrics = ChunkQualityMetrics()
        chunks = create_sample_chunks(3)
        
        result = metrics.evaluate("test_doc", chunks)
        
        assert result.doc_id == "test_doc"
        assert result.chunk_count == 3
        assert 0 <= result.intra_chunk_coherence <= 1
        assert 0 <= result.inter_chunk_separation <= 1
        assert 0 <= result.overall_score <= 1
    
    def test_evaluate_empty(self):
        """Test with empty chunks."""
        from evaluation import ChunkQualityMetrics
        
        metrics = ChunkQualityMetrics()
        result = metrics.evaluate("test_doc", [])
        
        assert result.chunk_count == 0
    
    def test_size_cv_calculation(self):
        """Test size coefficient of variation."""
        from evaluation import ChunkQualityMetrics
        
        metrics = ChunkQualityMetrics()
        chunks = create_sample_chunks(5)
        
        result = metrics.evaluate("test_doc", chunks)
        
        # Check that size_cv is computed
        assert result.size_coefficient_variation >= 0


class TestCoherenceScorer:
    """Tests for CoherenceScorer class."""
    
    def test_analyze_text(self):
        """Test coherence analysis."""
        from evaluation import CoherenceScorer
        
        scorer = CoherenceScorer()
        
        # Test with sample text
        text = "Machine learning is important. Deep learning uses neural networks. Training requires data."
        profile = scorer.analyze(text)
        
        assert profile.sentence_count >= 2
        assert 0 <= profile.global_coherence <= 1
        assert 0 <= profile.mean_local <= 1
    
    def test_score_chunk(self):
        """Test chunk scoring."""
        from evaluation import CoherenceScorer
        
        scorer = CoherenceScorer()
        score = scorer.score_chunk(SAMPLE_LONG_TEXT)
        
        assert 0 <= score <= 1
    
    def test_window_coherence(self):
        """Test sliding window coherence."""
        from evaluation import CoherenceScorer
        
        scorer = CoherenceScorer()
        scorer._lazy_init()
        
        # Create embeddings
        texts = ["Sentence one.", "Sentence two.", "Sentence three.", "Sentence four."]
        embeddings = scorer._get_embeddings(texts)
        
        coherences = scorer.compute_window_coherence(embeddings, window_size=2)
        
        assert len(coherences) == len(texts)


class TestBoundaryDetector:
    """Tests for BoundaryDetector class."""
    
    def test_detect_basic(self):
        """Test basic boundary detection."""
        from evaluation import BoundaryDetector
        
        detector = BoundaryDetector()
        boundaries = detector.detect(SAMPLE_LONG_TEXT)
        
        # Should find some boundaries in this text
        assert isinstance(boundaries, list)
    
    def test_detect_detailed(self):
        """Test detailed detection with strengths."""
        from evaluation import BoundaryDetector
        
        detector = BoundaryDetector()
        result = detector.detect_detailed(SAMPLE_LONG_TEXT)
        
        assert hasattr(result, 'positions')
        assert hasattr(result, 'strengths')
        assert hasattr(result, 'method')


class TestDepthScores:
    """Tests for depth score computation."""
    
    def test_compute_depth_scores(self):
        """Test TextTiling depth scores."""
        from evaluation import compute_depth_scores
        
        similarities = [0.8, 0.9, 0.3, 0.85, 0.75]
        depths = compute_depth_scores(similarities)
        
        assert len(depths) == len(similarities)
        # Position 2 (0.3) should have high depth (local minimum)
        assert depths[2] > depths[0]
    
    def test_empty_similarities(self):
        """Test with empty input."""
        from evaluation import compute_depth_scores
        
        depths = compute_depth_scores([])
        assert depths == []
        
        depths = compute_depth_scores([0.5])
        assert len(depths) == 1


class TestSegmentationMetrics:
    """Tests for segmentation comparison metrics."""
    
    def test_compute_metrics(self):
        """Test segmentation metrics computation."""
        from evaluation import compute_segmentation_metrics
        
        predicted = [100, 250, 400]
        reference = [105, 248, 405]
        
        result = compute_segmentation_metrics(
            predicted, reference, 
            text_length=500,
            window_size=20,
        )
        
        # Should have high precision/recall (boundaries are close)
        assert result.precision > 0.5
        assert result.recall > 0.5
        assert result.f1 > 0.5
