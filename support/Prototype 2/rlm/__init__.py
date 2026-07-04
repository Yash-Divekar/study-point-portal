"""
RLM Package - Recursive Language Model Controller.

Provides iterative chunk refinement through:
- Loss calculation
- Action selection and execution
- Convergence detection
"""

from .types import (
    RLMAction,
    RLMConfig,
    LossConfig,
    LossComponents,
    ChunkLoss,
    ActionCandidate,
    RefinementResult,
    RefinementHistory,
)

from .loss_components import (
    compute_coherence_loss,
    compute_separation_loss,
    compute_size_regularity_loss,
    compute_hierarchy_loss,
    compute_overlap_loss,
    get_chunk_coherence,
    compute_chunk_similarity,
    estimate_action_gradient,
)

from .losses import LossCalculator
from .actions import ActionExecutor
from .controller import RLMController

__all__ = [
    # Main classes
    "RLMController",
    "LossCalculator",
    "ActionExecutor",
    
    # Types
    "RLMAction",
    "RLMConfig",
    "LossConfig",
    "LossComponents",
    "ChunkLoss",
    "ActionCandidate",
    "RefinementResult",
    "RefinementHistory",
    
    # Loss functions
    "compute_coherence_loss",
    "compute_separation_loss",
    "compute_size_regularity_loss",
    "compute_hierarchy_loss",
    "compute_overlap_loss",
    "get_chunk_coherence",
    "compute_chunk_similarity",
    "estimate_action_gradient",
]
