"""
Boundary Detector - Topic Boundary Detection.

Implements TextTiling and C99-inspired boundary detection algorithms.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass

from .types import CoherenceProfile
from .coherence_scorer import CoherenceScorer, compute_depth_scores
from utils.logging import get_logger

logger = get_logger("BoundaryDetector")


@dataclass
class BoundaryResult:
    """Result from boundary detection."""
    positions: list[int]
    strengths: list[float]
    method: str
    threshold_used: float


class BoundaryDetector:
    """
    Topic boundary detector using neural embeddings.
    
    Methods:
    1. TextTiling-style depth scoring
    2. C99-inspired hierarchical clustering
    3. Adaptive thresholding based on document statistics
    
    Mathematical Foundation:
    
    TextTiling Depth Score:
        depth(i) = (left_peak - sim(i)) + (right_peak - sim(i))
        Boundary if depth(i) > mean(depths) + k * std(depths)
    
    C99-style:
        Build similarity matrix, apply hierarchical clustering
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        depth_threshold_factor: float = 1.0,
    ):
        self.scorer = CoherenceScorer(model_name)
        self.depth_threshold_factor = depth_threshold_factor
    
    def detect(
        self,
        text: str,
        min_segment_size: int = 100,
    ) -> list[int]:
        """
        Detect topic boundaries in text.
        
        Returns list of character positions where boundaries occur.
        """
        result = self.detect_detailed(text, min_segment_size)
        return result.positions
    
    def detect_detailed(
        self,
        text: str,
        min_segment_size: int = 100,
    ) -> BoundaryResult:
        """
        Detect boundaries with detailed information.
        """
        self.scorer._lazy_init()
        
        # Split into sentences
        sentences = self.scorer._split_sentences(text)
        
        if len(sentences) < 3:
            return BoundaryResult([], [], "none", 0.0)
        
        # Get embeddings
        embeddings = self.scorer._get_embeddings(sentences)
        
        # Compute adjacent similarities
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            similarities.append(sim)
        
        # Compute depth scores
        depths = compute_depth_scores(similarities)
        
        # Adaptive threshold
        if depths:
            mean_depth = np.mean(depths)
            std_depth = np.std(depths)
            threshold = mean_depth + self.depth_threshold_factor * std_depth
        else:
            threshold = 0.0
        
        # Find boundary positions above threshold
        positions = []
        strengths = []
        
        for i, depth in enumerate(depths):
            if depth > threshold:
                # Convert to character position
                char_pos = sum(len(s) + 1 for s in sentences[:i + 1])
                
                # Check minimum segment size
                last_pos = positions[-1] if positions else 0
                if char_pos - last_pos >= min_segment_size:
                    positions.append(char_pos)
                    strengths.append(depth)
        
        return BoundaryResult(
            positions=positions,
            strengths=strengths,
            method="texttiling",
            threshold_used=threshold,
        )
    
    def detect_from_embeddings(
        self,
        embeddings: np.ndarray,
        min_segment_sentences: int = 2,
    ) -> list[int]:
        """
        Detect boundaries from pre-computed embeddings.
        
        Returns sentence indices where boundaries should be placed.
        """
        if len(embeddings) < 3:
            return []
        
        # Adjacent similarities
        similarities = []
        for i in range(len(embeddings) - 1):
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            similarities.append(sim)
        
        # Depth scores
        depths = compute_depth_scores(similarities)
        
        if not depths:
            return []
        
        # Threshold
        threshold = np.mean(depths) + self.depth_threshold_factor * np.std(depths)
        
        # Find boundaries
        boundaries = []
        last_boundary = 0
        
        for i, depth in enumerate(depths):
            if depth > threshold and (i + 1 - last_boundary) >= min_segment_sentences:
                boundaries.append(i + 1)  # Boundary after sentence i
                last_boundary = i + 1
        
        return boundaries


def compute_segmentation_metrics(
    predicted_boundaries: list[int],
    reference_boundaries: list[int],
    text_length: int,
    window_size: int = 50,
) -> dict:
    """
    Compute segmentation quality metrics.
    
    Metrics:
    - Precision: Fraction of predicted boundaries near reference
    - Recall: Fraction of reference boundaries detected
    - F1: Harmonic mean
    - WindowDiff: Standard text segmentation metric
    """
    from .types import SegmentationMetrics
    
    tolerance = window_size
    
    # Count matches
    tp = 0
    for pred in predicted_boundaries:
        for ref in reference_boundaries:
            if abs(pred - ref) <= tolerance:
                tp += 1
                break
    
    fp = len(predicted_boundaries) - tp
    fn = len(reference_boundaries) - tp
    
    precision = tp / len(predicted_boundaries) if predicted_boundaries else 0.0
    recall = tp / len(reference_boundaries) if reference_boundaries else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    # WindowDiff
    window_diff = compute_window_diff(
        predicted_boundaries, 
        reference_boundaries, 
        text_length, 
        window_size
    )
    
    return SegmentationMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        window_diff=window_diff,
        true_positives=tp,
        false_positives=fp,
        false_negatives=fn,
    )


def compute_window_diff(
    predicted: list[int],
    reference: list[int],
    length: int,
    window_size: int = 50,
) -> float:
    """
    Compute WindowDiff metric.
    
    Measures disagreement between predicted and reference segmentations
    using a sliding window approach.
    """
    if length <= window_size:
        return 0.0
    
    # Convert to boundary indicator arrays
    pred_indicators = _to_indicators(predicted, length)
    ref_indicators = _to_indicators(reference, length)
    
    # Count disagreements
    errors = 0
    n_windows = length - window_size
    
    for i in range(n_windows):
        pred_count = sum(pred_indicators[i:i + window_size])
        ref_count = sum(ref_indicators[i:i + window_size])
        if pred_count != ref_count:
            errors += 1
    
    return errors / n_windows if n_windows > 0 else 0.0


def _to_indicators(positions: list[int], length: int) -> list[int]:
    """Convert position list to indicator array."""
    indicators = [0] * length
    for pos in positions:
        if 0 <= pos < length:
            indicators[pos] = 1
    return indicators
