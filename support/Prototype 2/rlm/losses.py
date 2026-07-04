"""
Loss Calculator - Main Loss Computation.

Orchestrates loss calculation using component functions.
"""

from typing import Optional

from memory.models import Chunk, OCRBlock
from .types import LossConfig, LossComponents, ChunkLoss
from .loss_components import (
    compute_coherence_loss,
    compute_separation_loss,
    compute_size_regularity_loss,
    compute_hierarchy_loss,
    compute_overlap_loss,
    get_chunk_coherence,
    compute_chunk_size_penalty,
    estimate_action_gradient,
)
from utils.logging import get_logger

logger = get_logger("LossCalculator")


class LossCalculator:
    """
    Loss calculator orchestrating component losses.
    
    Total loss is weighted combination:
        L = Σ w_i * L_i
    
    Components:
    - Coherence: Intra-chunk semantic unity
    - Separation: Inter-chunk distinctiveness
    - Size regularity: Uniformity of sizes
    - Hierarchy: Structural organization
    - Overlap: Redundancy between chunks
    """
    
    def __init__(
        self,
        config: Optional[LossConfig] = None,
        weights: Optional[dict[str, float]] = None,
    ):
        self.config = config or LossConfig()
        
        # Backward compatibility
        if weights:
            self.config.weights = {
                "coherence": weights.get("ocr_uncertainty", 0.25),
                "separation": weights.get("semantic_variance", 0.35),
                "size_regularity": 0.10,
                "hierarchy": weights.get("hierarchy_penalty", 0.20),
                "overlap": weights.get("chunk_overlap", 0.10),
            }
        
        logger.info(f"LossCalculator initialized")
    
    def calculate(
        self,
        chunks: list[Chunk],
        blocks: Optional[list[OCRBlock]] = None,
    ) -> LossComponents:
        """
        Calculate overall loss for chunks.
        
        Returns LossComponents with individual and total loss.
        """
        if not chunks:
            return LossComponents()
        
        # Compute components
        coherence = compute_coherence_loss(chunks)
        separation = compute_separation_loss(chunks)
        size_reg = compute_size_regularity_loss(chunks)
        hierarchy = compute_hierarchy_loss(chunks, self.config)
        overlap = compute_overlap_loss(chunks)
        
        # Weighted total
        w = self.config.weights
        total = (
            w["coherence"] * coherence +
            w["separation"] * separation +
            w["size_regularity"] * size_reg +
            w["hierarchy"] * hierarchy +
            w["overlap"] * overlap
        )
        
        return LossComponents(
            coherence=coherence,
            separation=separation,
            size_regularity=size_reg,
            hierarchy=hierarchy,
            overlap=overlap,
            total=total,
        )
    
    def calculate_per_chunk(self, chunks: list[Chunk]) -> list[ChunkLoss]:
        """Calculate loss for each individual chunk."""
        results = []
        
        for chunk in chunks:
            coherence = 1.0 - get_chunk_coherence(chunk)
            size_penalty = compute_chunk_size_penalty(
                chunk, self.config.target_chunk_size
            )
            confidence_loss = 1.0 - chunk.confidence
            
            total = 0.4 * coherence + 0.3 * size_penalty + 0.3 * confidence_loss
            
            results.append(ChunkLoss(
                chunk_id=chunk.chunk_id,
                coherence=coherence,
                size_penalty=size_penalty,
                confidence=confidence_loss,
                total=total,
            ))
        
        return results
    
    def get_worst_chunks(
        self,
        chunks: list[Chunk],
        n: int = 5,
    ) -> list[tuple[Chunk, float]]:
        """Get chunks with highest loss."""
        chunk_losses = self.calculate_per_chunk(chunks)
        chunk_losses.sort(key=lambda x: x.total, reverse=True)
        
        result = []
        for cl in chunk_losses[:n]:
            chunk = next((c for c in chunks if c.chunk_id == cl.chunk_id), None)
            if chunk:
                result.append((chunk, cl.total))
        
        return result
    
    def estimate_action_gradient(
        self,
        chunks: list[Chunk],
        action_type: str,
        target_idx: int,
    ) -> float:
        """Estimate gradient for a potential action."""
        return estimate_action_gradient(
            chunks, action_type, target_idx, self.config
        )
    
    def compute_loss_delta(
        self,
        loss_before: LossComponents,
        loss_after: LossComponents,
    ) -> dict:
        """Compute detailed loss change."""
        delta = loss_before - loss_after
        
        return {
            "total_improvement": delta.total,
            "coherence_improvement": delta.coherence,
            "separation_improvement": delta.separation,
            "improved": delta.total > 0,
        }
