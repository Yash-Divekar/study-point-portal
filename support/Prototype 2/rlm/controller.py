"""
RLM Controller - Main Refinement Orchestration.

Slim controller orchestrating iterative chunk refinement.
"""

import time
from typing import Optional, Callable

from memory.models import Chunk, OCRBlock
from utils.logging import get_logger

from .types import (
    RLMConfig,
    RLMAction,
    RefinementResult,
    RefinementHistory,
)
from .losses import LossCalculator
from .actions import ActionExecutor

logger = get_logger("RLMController")


class RLMController:
    """
    RLM Controller for chunk refinement.
    
    Orchestrates iterative improvement through:
    1. Loss calculation
    2. Action candidate generation
    3. Best-action selection (greedy or gradient)
    4. Action execution
    5. Convergence detection
    """
    
    def __init__(
        self,
        config: Optional[RLMConfig] = None,
        loss_calculator: Optional[LossCalculator] = None,
        embedding_fn: Optional[Callable[[str], list[float]]] = None,
        # Legacy parameters
        max_iterations: int = 5,
        loss_threshold: float = 0.25,
        convergence_epsilon: float = 0.01,
    ):
        if config:
            self.config = config
        else:
            self.config = RLMConfig(
                max_iterations=max_iterations,
                loss_threshold=loss_threshold,
                convergence_epsilon=convergence_epsilon,
            )
        
        self.loss_calculator = loss_calculator or LossCalculator()
        self.action_executor = ActionExecutor(
            config=self.config,
            embedding_fn=embedding_fn,
        )
        
        logger.info(f"RLMController initialized (max_iter={self.config.max_iterations})")
    
    def refine(
        self,
        doc_id: str,
        chunks: list[Chunk],
        blocks: Optional[list[OCRBlock]] = None,
    ) -> tuple[list[Chunk], RefinementHistory]:
        """
        Iteratively refine chunks.
        
        Returns:
            (refined_chunks, history)
        """
        start_time = time.time()
        
        if not chunks:
            return chunks, RefinementHistory(
                doc_id=doc_id,
                initial_chunk_count=0,
                final_chunk_count=0,
                initial_loss=0.0,
                final_loss=0.0,
                total_iterations=0,
            )
        
        initial_loss = self.loss_calculator.calculate(chunks, blocks)
        history = RefinementHistory(
            doc_id=doc_id,
            initial_chunk_count=len(chunks),
            final_chunk_count=len(chunks),
            initial_loss=initial_loss.total,
            final_loss=initial_loss.total,
            total_iterations=0,
        )
        
        # Check if already good enough
        if initial_loss.total < self.config.loss_threshold:
            history.converged = True
            history.convergence_reason = "below_threshold"
            return chunks, history
        
        current_chunks = list(chunks)
        current_loss = initial_loss.total
        
        for iteration in range(self.config.max_iterations):
            # Find candidates
            candidates = self.action_executor.find_candidates(current_chunks)
            
            if not candidates or candidates[0].estimated_gradient <= 0:
                history.converged = True
                history.convergence_reason = "no_beneficial_actions"
                break
            
            # Select best action
            best = candidates[0]
            
            # Execute
            new_chunks = self.action_executor.execute(
                current_chunks, best, doc_id
            )
            
            # Calculate new loss
            new_loss_components = self.loss_calculator.calculate(new_chunks, blocks)
            new_loss = new_loss_components.total
            
            # Record result
            affected_ids = [current_chunks[i].chunk_id for i in best.target_indices if i < len(current_chunks)]
            
            result = RefinementResult(
                iteration=iteration + 1,
                action=best.action,
                affected_chunks=affected_ids,
                loss_before=current_loss,
                loss_after=new_loss,
                improved=new_loss < current_loss,
            )
            history.iterations.append(result)
            
            # Accept if improved
            if new_loss < current_loss:
                improvement = current_loss - new_loss
                current_chunks = new_chunks
                current_loss = new_loss
                
                # Check convergence
                if improvement < self.config.convergence_epsilon:
                    history.converged = True
                    history.convergence_reason = "epsilon_convergence"
                    break
                
                # Check threshold
                if current_loss < self.config.loss_threshold:
                    history.converged = True
                    history.convergence_reason = "below_threshold"
                    break
        
        history.final_chunk_count = len(current_chunks)
        history.final_loss = current_loss
        history.total_iterations = len(history.iterations)
        history.total_time_seconds = time.time() - start_time
        
        if not history.converged:
            history.convergence_reason = "max_iterations_reached"
        
        logger.info(
            f"Refinement complete: {history.initial_chunk_count}→{history.final_chunk_count} chunks, "
            f"loss: {history.initial_loss:.3f}→{history.final_loss:.3f}"
        )
        
        return current_chunks, history
    
    def quick_refine(
        self,
        chunks: list[Chunk],
        doc_id: str = "doc",
    ) -> list[Chunk]:
        """Quick refinement returning only chunks."""
        refined, _ = self.refine(doc_id, chunks)
        return refined
    
    def evaluate_chunks(
        self,
        chunks: list[Chunk],
    ) -> dict:
        """Evaluate chunk quality without refinement."""
        loss = self.loss_calculator.calculate(chunks)
        per_chunk = self.loss_calculator.calculate_per_chunk(chunks)
        
        return {
            "total_loss": loss.total,
            "components": loss.to_dict(),
            "chunk_losses": [cl.to_dict() for cl in per_chunk],
            "worst_chunks": [cl.chunk_id for cl in sorted(per_chunk, key=lambda x: x.total, reverse=True)[:3]],
        }
