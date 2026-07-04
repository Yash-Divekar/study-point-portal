"""
Evaluation Package - Research-Grade Metrics.

Provides comprehensive evaluation for chunk quality assessment:
- Core metrics (coherence, separation, coverage)
- Boundary detection and evaluation
- Ablation study framework
"""

from .types import (
    EvaluationResult,
    ChunkMetrics,
    CoherenceProfile,
    SegmentationMetrics,
    MetricLevel,
    QUALITY_THRESHOLDS,
    classify_quality,
)

from .coherence_scorer import (
    CoherenceScorer,
    compute_depth_scores,
)

from .boundary_detector import (
    BoundaryDetector,
    BoundaryResult,
    compute_segmentation_metrics,
    compute_window_diff,
)

from .metrics import ChunkQualityMetrics

from .ablation_config import (
    AblationComponent,
    AblationConfig,
    AblationResult,
    AblationComparison,
)

from .ablation_runner import AblationStudy

__all__ = [
    # Core evaluation
    "ChunkQualityMetrics",
    "EvaluationResult",
    "ChunkMetrics",
    
    # Coherence
    "CoherenceScorer",
    "CoherenceProfile",
    "compute_depth_scores",
    
    # Boundary detection
    "BoundaryDetector",
    "BoundaryResult",
    "SegmentationMetrics",
    "compute_segmentation_metrics",
    "compute_window_diff",
    
    # Quality levels
    "MetricLevel",
    "QUALITY_THRESHOLDS",
    "classify_quality",
    
    # Ablation
    "AblationStudy",
    "AblationComponent",
    "AblationConfig",
    "AblationResult",
    "AblationComparison",
]
