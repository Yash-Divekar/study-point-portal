"""
Evaluation Types and Result Dataclasses.

Contains all dataclasses and type definitions for evaluation.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class MetricLevel(Enum):
    """Quality level thresholds."""
    EXCELLENT = "excellent"
    GOOD = "good"
    ACCEPTABLE = "acceptable"
    POOR = "poor"


@dataclass
class EvaluationResult:
    """
    Comprehensive evaluation result for a document.
    
    Contains:
    - Core quality metrics (coherence, separation, etc.)
    - Boundary metrics (precision, recall, F1)
    - Overall composite score
    """
    doc_id: str
    chunk_count: int
    
    # Core metrics
    intra_chunk_coherence: float = 0.0
    inter_chunk_separation: float = 0.0
    size_coefficient_variation: float = 0.0
    coverage_ratio: float = 0.0
    
    # Boundary metrics (if ground truth available)
    boundary_precision: float = 0.0
    boundary_recall: float = 0.0
    boundary_f1: float = 0.0
    
    # Window-based metrics
    window_diff: float = 0.0
    
    # Overall
    overall_score: float = 0.0
    quality_level: MetricLevel = MetricLevel.ACCEPTABLE
    
    # Timing
    evaluation_time_ms: float = 0.0
    
    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "chunk_count": self.chunk_count,
            "core_metrics": {
                "intra_chunk_coherence": round(self.intra_chunk_coherence, 4),
                "inter_chunk_separation": round(self.inter_chunk_separation, 4),
                "size_coefficient_variation": round(self.size_coefficient_variation, 4),
                "coverage_ratio": round(self.coverage_ratio, 4),
            },
            "boundary_metrics": {
                "precision": round(self.boundary_precision, 4),
                "recall": round(self.boundary_recall, 4),
                "f1": round(self.boundary_f1, 4),
                "window_diff": round(self.window_diff, 4),
            },
            "overall_score": round(self.overall_score, 4),
            "quality_level": self.quality_level.value,
            "evaluation_time_ms": round(self.evaluation_time_ms, 2),
        }


@dataclass
class ChunkMetrics:
    """Per-chunk metrics."""
    chunk_id: str
    coherence: float
    size: int
    sentence_count: int
    avg_sentence_length: float
    confidence: float
    
    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "coherence": round(self.coherence, 4),
            "size": self.size,
            "sentence_count": self.sentence_count,
            "avg_sentence_length": round(self.avg_sentence_length, 2),
            "confidence": round(self.confidence, 4),
        }


@dataclass
class CoherenceProfile:
    """Coherence analysis profile for text."""
    sentence_count: int
    local_coherence_scores: list[float] = field(default_factory=list)
    global_coherence: float = 0.0
    
    # Statistics
    mean_local: float = 0.0
    std_local: float = 0.0
    min_local: float = 0.0
    
    # Detected boundaries
    boundary_positions: list[int] = field(default_factory=list)
    boundary_strengths: list[float] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        return {
            "sentence_count": self.sentence_count,
            "global_coherence": round(self.global_coherence, 4),
            "mean_local_coherence": round(self.mean_local, 4),
            "std_local_coherence": round(self.std_local, 4),
            "boundary_count": len(self.boundary_positions),
        }


@dataclass
class SegmentationMetrics:
    """Metrics comparing predicted vs. reference segmentation."""
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    window_diff: float = 0.0
    pk: float = 0.0  # Beeferman's Pk metric
    
    # Counts
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    
    def to_dict(self) -> dict:
        return {
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "window_diff": round(self.window_diff, 4),
            "pk": round(self.pk, 4),
        }


# Quality thresholds for interpretation
QUALITY_THRESHOLDS = {
    "coherence": {"excellent": 0.75, "good": 0.65, "acceptable": 0.55},
    "separation": {"excellent": 0.60, "good": 0.50, "acceptable": 0.40},
    "size_cv": {"excellent": 0.20, "good": 0.30, "acceptable": 0.40},
    "coverage": {"excellent": 0.98, "good": 0.95, "acceptable": 0.90},
}


def classify_quality(metric: str, value: float) -> MetricLevel:
    """Classify a metric value into quality level."""
    thresholds = QUALITY_THRESHOLDS.get(metric, {})
    
    if not thresholds:
        return MetricLevel.ACCEPTABLE
    
    # For size_cv, lower is better
    if metric == "size_cv":
        if value <= thresholds["excellent"]:
            return MetricLevel.EXCELLENT
        elif value <= thresholds["good"]:
            return MetricLevel.GOOD
        elif value <= thresholds["acceptable"]:
            return MetricLevel.ACCEPTABLE
        else:
            return MetricLevel.POOR
    else:
        # Higher is better
        if value >= thresholds["excellent"]:
            return MetricLevel.EXCELLENT
        elif value >= thresholds["good"]:
            return MetricLevel.GOOD
        elif value >= thresholds["acceptable"]:
            return MetricLevel.ACCEPTABLE
        else:
            return MetricLevel.POOR
