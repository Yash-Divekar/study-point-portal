"""
RLM Types and Configuration.

Contains dataclasses and configuration for the RLM controller.
"""

from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class RLMAction(Enum):
    """Available refinement actions."""
    SPLIT_CHUNK = "split_chunk"
    MERGE_CHUNKS = "merge_chunks"
    REEMBED_CHUNK = "reembed_chunk"
    BOUNDARY_ADJUST = "boundary_adjust"
    NO_ACTION = "no_action"


@dataclass
class RLMConfig:
    """Configuration for RLM controller."""
    max_iterations: int = 5
    loss_threshold: float = 0.25
    convergence_epsilon: float = 0.01
    
    # Action thresholds
    split_max_length: int = 1200
    split_min_coherence: float = 0.55
    merge_min_similarity: float = 0.70
    merge_max_combined_size: int = 1000
    reembed_confidence_threshold: float = 0.65
    
    # Selection strategy
    use_greedy_selection: bool = True
    
    def to_dict(self) -> dict:
        return {
            "max_iterations": self.max_iterations,
            "loss_threshold": self.loss_threshold,
            "convergence_epsilon": self.convergence_epsilon,
            "action_thresholds": {
                "split_max_length": self.split_max_length,
                "split_min_coherence": self.split_min_coherence,
                "merge_min_similarity": self.merge_min_similarity,
                "merge_max_combined_size": self.merge_max_combined_size,
                "reembed_confidence_threshold": self.reembed_confidence_threshold,
            },
        }


@dataclass
class LossConfig:
    """Configuration for loss calculation."""
    weights: dict = field(default_factory=lambda: {
        "coherence": 0.30,
        "separation": 0.25,
        "size_regularity": 0.15,
        "hierarchy": 0.15,
        "overlap": 0.15,
    })
    
    target_chunk_size: int = 500
    target_coherence: float = 0.65
    target_separation: float = 0.50
    
    orphan_weight: float = 0.6
    mismatch_weight: float = 0.4


@dataclass
class LossComponents:
    """Individual loss component values."""
    coherence: float = 0.0
    separation: float = 0.0
    size_regularity: float = 0.0
    hierarchy: float = 0.0
    overlap: float = 0.0
    total: float = 0.0
    
    # Backward compatibility
    @property
    def ocr_uncertainty(self) -> float:
        return 1.0 - self.coherence
    
    @property
    def semantic_variance(self) -> float:
        return 1.0 - self.separation
    
    @property
    def hierarchy_penalty(self) -> float:
        return self.hierarchy
    
    @property
    def chunk_overlap(self) -> float:
        return self.overlap
    
    def to_dict(self) -> dict:
        return {
            "coherence": round(self.coherence, 4),
            "separation": round(self.separation, 4),
            "size_regularity": round(self.size_regularity, 4),
            "hierarchy": round(self.hierarchy, 4),
            "overlap": round(self.overlap, 4),
            "total": round(self.total, 4),
        }
    
    def __sub__(self, other: "LossComponents") -> "LossComponents":
        """Difference between loss states."""
        return LossComponents(
            coherence=self.coherence - other.coherence,
            separation=self.separation - other.separation,
            size_regularity=self.size_regularity - other.size_regularity,
            hierarchy=self.hierarchy - other.hierarchy,
            overlap=self.overlap - other.overlap,
            total=self.total - other.total,
        )


@dataclass
class ChunkLoss:
    """Loss breakdown for a single chunk."""
    chunk_id: str
    coherence: float
    size_penalty: float
    confidence: float
    total: float
    
    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "coherence": round(self.coherence, 4),
            "size_penalty": round(self.size_penalty, 4),
            "confidence": round(self.confidence, 4),
            "total": round(self.total, 4),
        }


@dataclass
class ActionCandidate:
    """Candidate action with expected gradient."""
    action: RLMAction
    target_indices: list[int]
    estimated_gradient: float
    reason: str
    
    def to_dict(self) -> dict:
        return {
            "action": self.action.value,
            "target_indices": self.target_indices,
            "estimated_gradient": round(self.estimated_gradient, 4),
            "reason": self.reason,
        }


@dataclass
class RefinementResult:
    """Result of a single refinement iteration."""
    iteration: int
    action: RLMAction
    affected_chunks: list[str]
    loss_before: float
    loss_after: float
    improved: bool
    loss_delta: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        return {
            "iteration": self.iteration,
            "action": self.action.value,
            "affected_chunks": self.affected_chunks,
            "loss_before": round(self.loss_before, 4),
            "loss_after": round(self.loss_after, 4),
            "improved": self.improved,
        }


@dataclass
class RefinementHistory:
    """Complete refinement history."""
    doc_id: str
    initial_chunk_count: int
    final_chunk_count: int
    initial_loss: float
    final_loss: float
    total_iterations: int
    total_time_seconds: float = 0.0
    iterations: list[RefinementResult] = field(default_factory=list)
    converged: bool = False
    convergence_reason: str = ""
    
    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "initial_chunk_count": self.initial_chunk_count,
            "final_chunk_count": self.final_chunk_count,
            "initial_loss": round(self.initial_loss, 4),
            "final_loss": round(self.final_loss, 4),
            "loss_improvement": round(self.initial_loss - self.final_loss, 4),
            "total_iterations": self.total_iterations,
            "total_time_seconds": round(self.total_time_seconds, 2),
            "converged": self.converged,
            "convergence_reason": self.convergence_reason,
        }
