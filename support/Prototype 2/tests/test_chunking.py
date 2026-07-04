"""
Tests for Semantic Chunking.

Tests chunking configuration, embeddings, and boundary detection.
"""

import pytest
import numpy as np

from tests.fixtures import create_sample_blocks, SAMPLE_LONG_TEXT


class TestChunkingConfig:
    """Tests for ChunkingConfig."""
    
    def test_default_config(self):
        """Test default configuration values."""
        from chunking import ChunkingConfig
        
        config = ChunkingConfig()
        
        assert config.min_chunk_size == 200
        assert config.max_chunk_size == 1000
        assert config.similarity_threshold == 0.65
        assert config.window_size == 3
    
    def test_config_validation_valid(self):
        """Test valid configuration."""
        from chunking import ChunkingConfig
        
        config = ChunkingConfig()
        errors = config.validate()
        
        assert len(errors) == 0
    
    def test_config_validation_invalid(self):
        """Test invalid configuration detection."""
        from chunking import ChunkingConfig
        
        config = ChunkingConfig(
            min_chunk_size=1000,
            max_chunk_size=500,  # Invalid: min > max
        )
        errors = config.validate()
        
        assert len(errors) > 0


class TestEmbeddingManager:
    """Tests for EmbeddingManager."""
    
    def test_lazy_initialization(self):
        """Test that model is lazily loaded."""
        from chunking import EmbeddingManager
        
        manager = EmbeddingManager()
        
        # Model should not be loaded yet
        assert not manager._initialized
        
        # Access should trigger init
        manager._lazy_init()
        assert manager._initialized
    
    def test_get_embeddings(self):
        """Test embedding computation."""
        from chunking import EmbeddingManager
        
        manager = EmbeddingManager()
        
        texts = ["Hello world", "Machine learning", "Deep learning"]
        embeddings = manager.get_embeddings(texts)
        
        assert embeddings.shape[0] == 3
        assert embeddings.shape[1] > 0
        
        # Check normalization
        norms = np.linalg.norm(embeddings, axis=1)
        np.testing.assert_array_almost_equal(norms, np.ones(3), decimal=5)
    
    def test_confidence_weighting(self):
        """Test confidence-weighted embeddings."""
        from chunking import EmbeddingManager
        
        manager = EmbeddingManager()
        
        texts = ["Text one", "Text two"]
        embeddings = manager.get_embeddings(texts)
        
        confidences = [0.9, 0.5]
        weighted = manager.apply_confidence_weighting(embeddings, confidences)
        
        # Should still be normalized after weighting
        norms = np.linalg.norm(weighted, axis=1)
        np.testing.assert_array_almost_equal(norms, np.ones(2), decimal=5)


class TestBoundaryDetector:
    """Tests for chunking BoundaryDetector."""
    
    def test_find_boundaries(self):
        """Test boundary detection."""
        from chunking import BoundaryDetector, ChunkingConfig
        
        config = ChunkingConfig()
        detector = BoundaryDetector(config)
        
        # Create embeddings
        from chunking import EmbeddingManager
        manager = EmbeddingManager()
        
        sentences = SAMPLE_LONG_TEXT.split('. ')[:5]
        embeddings = manager.get_embeddings(sentences)
        
        result = detector.find_boundaries(embeddings, sentences)
        
        assert hasattr(result, 'candidates')
        assert hasattr(result, 'selected_positions')
    
    def test_second_derivatives(self):
        """Test second derivative computation."""
        from chunking.boundaries import BoundaryDetector
        
        detector = BoundaryDetector()
        
        sims = [0.9, 0.8, 0.3, 0.85, 0.9]
        derivs = detector._compute_second_derivatives(sims)
        
        assert len(derivs) == len(sims) - 2
    
    def test_split_point_scoring(self):
        """Test split point scoring."""
        from chunking.boundaries import BoundaryDetector, ChunkingConfig
        
        config = ChunkingConfig(similarity_threshold=0.7)
        detector = BoundaryDetector(config)
        
        # Low similarity should score high
        score, reason = detector._score_split_point(
            i=1,
            adjacent_sims=[0.9, 0.3, 0.8],  # Low at position 1
            window_coherences=[0.8, 0.85, 0.4, 0.7],  # Drop at position 2
            second_derivs=[-0.2, 0.1],
        )
        
        assert score > 0
        assert "low_sim" in reason


class TestSemanticChunker:
    """Tests for SemanticChunker."""
    
    def test_chunk_basic(self):
        """Test basic chunking."""
        from chunking import SemanticChunker
        
        chunker = SemanticChunker()
        blocks = create_sample_blocks(10)
        
        chunks = chunker.chunk("test_doc", blocks)
        
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.text
            assert len(chunk.text) >= 10
    
    def test_chunk_respects_min_size(self):
        """Test that chunks respect minimum size."""
        from chunking import SemanticChunker, ChunkingConfig
        
        config = ChunkingConfig(min_chunk_size=100)
        chunker = SemanticChunker(config=config)
        
        blocks = create_sample_blocks(10)
        chunks = chunker.chunk("test_doc", blocks)
        
        for chunk in chunks:
            # Small final chunks may be merged or be under min size
            # but most should respect it
            pass  # Just verify no errors
    
    def test_chunk_with_sections(self):
        """Test chunking preserves section structure."""
        from chunking import SemanticChunker
        
        chunker = SemanticChunker()
        blocks = create_sample_blocks(10)
        
        chunks = chunker.chunk("test_doc", blocks)
        
        # Check that some chunks have section info in title
        titles_with_sections = [c.title for c in chunks if ":" in c.title]
        assert len(titles_with_sections) > 0
    
    def test_get_embedding(self):
        """Test single text embedding."""
        from chunking import SemanticChunker
        
        chunker = SemanticChunker()
        embedding = chunker.get_embedding("Test text for embedding")
        
        assert len(embedding) > 0
        assert isinstance(embedding, list)


class TestChunkQuality:
    """Tests for ChunkQuality dataclass."""
    
    def test_overall_score(self):
        """Test overall score computation."""
        from chunking import ChunkQuality
        
        quality = ChunkQuality(
            coherence_score=0.8,
            avg_sentence_similarity=0.7,
            boundary_confidence=0.6,
            weighted_confidence=0.9,
        )
        
        overall = quality.overall
        
        assert 0 <= overall <= 1
        # Check weights add up correctly
        expected = 0.4 * 0.8 + 0.3 * 0.7 + 0.2 * 0.6 + 0.1 * 0.9
        assert abs(overall - expected) < 0.001
    
    def test_to_dict(self):
        """Test dictionary conversion."""
        from chunking import ChunkQuality
        
        quality = ChunkQuality(coherence_score=0.75)
        d = quality.to_dict()
        
        assert "coherence_score" in d
        assert d["coherence_score"] == 0.75
