"""
Chunking Configuration and Types.

Contains dataclasses and configuration for semantic chunking.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TextSegment:
    """Text segment with metadata from OCR."""
    text: str
    page: int
    block_id: str
    block_type: str
    confidence: float = 1.0


@dataclass
class ChunkingConfig:
    """
    Configuration for semantic chunking.
    
    Mathematical justifications:
    - min_chunk_size: Minimum tokens for meaningful embedding (research suggests 50+ words)
    - max_chunk_size: Upper bound to prevent context window overflow
    - target_chunk_size: Optimal size balancing coherence and coverage
    - similarity_threshold: Based on TextTiling threshold research (0.6-0.7 typical)
    - window_size: Sliding window for noise-robust boundary detection
    """
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    min_chunk_size: int = 200
    max_chunk_size: int = 1000
    target_chunk_size: int = 500
    
    # Similarity thresholds
    similarity_threshold: float = 0.65
    coherence_min_threshold: float = 0.55
    
    # Sliding window parameters
    window_size: int = 3
    
    # Confidence weighting (OCR quality integration)
    use_confidence_weighting: bool = True
    
    # Cross-chunk contrastive signal
    contrastive_margin: float = 0.2
    use_cross_chunk_contrastive: bool = True
    
    # Second derivative detection for topic shifts
    use_second_derivative: bool = True
    second_derivative_threshold: float = 0.1
    
    # Batch processing
    batch_size: int = 32
    
    def validate(self) -> list[str]:
        """Validate configuration, return list of errors."""
        errors = []
        if self.min_chunk_size >= self.max_chunk_size:
            errors.append("min_chunk_size must be < max_chunk_size")
        if not 0 < self.similarity_threshold < 1:
            errors.append("similarity_threshold must be in (0, 1)")
        if self.window_size < 1:
            errors.append("window_size must be >= 1")
        return errors


@dataclass 
class ChunkQuality:
    """
    Quality metrics for a single chunk.
    
    Metrics:
    - coherence_score: Intra-chunk semantic similarity (0-1, higher=better)
    - avg_sentence_similarity: Mean pairwise sentence similarity
    - boundary_confidence: Confidence in chunk boundary placement
    - weighted_confidence: OCR confidence contribution
    """
    coherence_score: float = 0.0
    avg_sentence_similarity: float = 0.0
    boundary_confidence: float = 0.0
    weighted_confidence: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "coherence_score": round(self.coherence_score, 4),
            "avg_sentence_similarity": round(self.avg_sentence_similarity, 4),
            "boundary_confidence": round(self.boundary_confidence, 4),
            "weighted_confidence": round(self.weighted_confidence, 4),
        }
    
    @property
    def overall(self) -> float:
        """Weighted overall quality score."""
        return (
            0.4 * self.coherence_score +
            0.3 * self.avg_sentence_similarity +
            0.2 * self.boundary_confidence +
            0.1 * self.weighted_confidence
        )


@dataclass
class SplitCandidate:
    """Candidate split point with scoring."""
    position: int  # Sentence index
    char_position: int  # Character position
    score: float  # Split score (higher = better split point)
    reason: str = ""
    
    adjacent_similarity: float = 0.0
    coherence_drop: float = 0.0
    second_derivative: float = 0.0
