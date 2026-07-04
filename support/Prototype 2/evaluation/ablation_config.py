"""
Ablation Configuration and Types.

Configuration management for ablation studies.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class AblationComponent(Enum):
    """Components that can be ablated."""
    LAYOUT_DETECTION = "layout_detection"
    SEMANTIC_CHUNKING = "semantic_chunking"
    CONFIDENCE_WEIGHTING = "confidence_weighting"
    SLIDING_WINDOW = "sliding_window"
    SECOND_DERIVATIVE = "second_derivative"
    RLM_REFINEMENT = "rlm_refinement"
    CROSS_CHUNK_CONTRASTIVE = "cross_chunk_contrastive"
    HIERARCHY_CONSTRUCTION = "hierarchy_construction"


@dataclass
class AblationConfig:
    """
    Configuration for an ablation experiment run.
    
    Each flag controls whether a component is enabled.
    """
    name: str = "baseline"
    description: str = ""
    
    # Component flags
    layout_detection: bool = True
    semantic_chunking: bool = True
    confidence_weighting: bool = True
    sliding_window: bool = True
    second_derivative: bool = True
    rlm_refinement: bool = True
    cross_chunk_contrastive: bool = True
    hierarchy_construction: bool = True
    
    # Hyperparameters
    min_chunk_size: int = 200
    max_chunk_size: int = 1000
    similarity_threshold: float = 0.65
    window_size: int = 3
    rlm_max_iterations: int = 5
    
    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "components": {
                "layout_detection": self.layout_detection,
                "semantic_chunking": self.semantic_chunking,
                "confidence_weighting": self.confidence_weighting,
                "sliding_window": self.sliding_window,
                "second_derivative": self.second_derivative,
                "rlm_refinement": self.rlm_refinement,
                "cross_chunk_contrastive": self.cross_chunk_contrastive,
                "hierarchy_construction": self.hierarchy_construction,
            },
            "hyperparameters": {
                "min_chunk_size": self.min_chunk_size,
                "max_chunk_size": self.max_chunk_size,
                "similarity_threshold": self.similarity_threshold,
                "window_size": self.window_size,
                "rlm_max_iterations": self.rlm_max_iterations,
            },
        }
    
    @classmethod
    def baseline(cls) -> "AblationConfig":
        """Full baseline configuration."""
        return cls(
            name="baseline",
            description="Full system with all components enabled",
        )
    
    @classmethod
    def ablate(
        cls,
        component: AblationComponent,
    ) -> "AblationConfig":
        """Create config with one component disabled."""
        config = cls.baseline()
        config.name = f"ablate_{component.value}"
        config.description = f"Baseline with {component.value} disabled"
        
        # Disable the component
        setattr(config, component.value, False)
        
        return config
    
    @classmethod
    def minimal(cls) -> "AblationConfig":
        """Minimal configuration (all enhancements disabled)."""
        return cls(
            name="minimal",
            description="Minimal system with enhancements disabled",
            confidence_weighting=False,
            sliding_window=False,
            second_derivative=False,
            rlm_refinement=False,
            cross_chunk_contrastive=False,
        )


@dataclass
class AblationResult:
    """Result from a single ablation run."""
    config_name: str
    doc_id: str
    
    # Metrics
    coherence: float = 0.0
    separation: float = 0.0
    size_cv: float = 0.0
    coverage: float = 0.0
    overall_score: float = 0.0
    
    # Resources
    processing_time_ms: float = 0.0
    chunk_count: int = 0
    
    def to_dict(self) -> dict:
        return {
            "config_name": self.config_name,
            "doc_id": self.doc_id,
            "metrics": {
                "coherence": round(self.coherence, 4),
                "separation": round(self.separation, 4),
                "size_cv": round(self.size_cv, 4),
                "coverage": round(self.coverage, 4),
                "overall_score": round(self.overall_score, 4),
            },
            "resources": {
                "processing_time_ms": round(self.processing_time_ms, 2),
                "chunk_count": self.chunk_count,
            },
        }


@dataclass
class AblationComparison:
    """Comparison between baseline and ablated configuration."""
    baseline_name: str
    ablated_name: str
    component_ablated: str
    
    # Deltas (baseline - ablated)
    coherence_delta: float = 0.0
    separation_delta: float = 0.0
    overall_delta: float = 0.0
    time_delta: float = 0.0
    
    # Significance
    significant: bool = False
    p_value: float = 1.0
    
    def to_dict(self) -> dict:
        return {
            "baseline": self.baseline_name,
            "ablated": self.ablated_name,
            "component": self.component_ablated,
            "deltas": {
                "coherence": round(self.coherence_delta, 4),
                "separation": round(self.separation_delta, 4),
                "overall": round(self.overall_delta, 4),
                "time_ms": round(self.time_delta, 2),
            },
            "significant": self.significant,
            "p_value": round(self.p_value, 4),
        }
