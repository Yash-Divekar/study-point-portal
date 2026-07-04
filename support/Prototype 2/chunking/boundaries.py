"""
Boundary Detection Algorithms for Semantic Chunking.

Implements multiple boundary detection strategies:
1. Adjacent similarity drop
2. Sliding window coherence drop
3. Second derivative (inflection point) detection
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass

from .config import ChunkingConfig, SplitCandidate
from .embeddings import compute_adjacent_similarities, compute_window_coherence
from utils.logging import get_logger

logger = get_logger("Boundaries")


@dataclass
class BoundaryResult:
    """Result of boundary detection."""
    candidates: list[SplitCandidate]
    selected_positions: list[int]
    method_scores: dict


class BoundaryDetector:
    """
    Multi-method boundary detector for semantic chunking.
    
    Mathematical Foundation:
    
    1. Adjacent Similarity Drop:
       Boundary at i if sim(s_i, s_{i+1}) < threshold
       
    2. Sliding Window Coherence:
       Boundary at i if C_window(i) - C_window(i+1) > drop_threshold
       
    3. Second Derivative (Inflection Detection):
       Δsim(i) = sim(i, i+1) - sim(i-1, i)
       Δ²sim(i) = Δsim(i+1) - Δsim(i)
       Boundary if Δ²sim(i) < -threshold (sharp change in slope)
    """
    
    def __init__(self, config: Optional[ChunkingConfig] = None):
        self.config = config or ChunkingConfig()
    
    def find_boundaries(
        self,
        embeddings: np.ndarray,
        sentences: list[str],
    ) -> BoundaryResult:
        """
        Find optimal boundary positions using multiple methods.
        
        Args:
            embeddings: Normalized sentence embeddings
            sentences: Original sentences (for size calculations)
            
        Returns:
            BoundaryResult with candidates and selected positions
        """
        n = len(embeddings)
        if n < 3:
            return BoundaryResult([], [], {})
        
        # Compute signals from each method
        adjacent_sims = compute_adjacent_similarities(embeddings)
        window_coherences = compute_window_coherence(
            embeddings, 
            self.config.window_size
        )
        second_derivs = self._compute_second_derivatives(adjacent_sims)
        
        # Build character position map
        char_positions = self._build_char_positions(sentences)
        
        # Score each potential split point
        candidates = []
        for i in range(len(adjacent_sims)):
            score, reason = self._score_split_point(
                i=i,
                adjacent_sims=adjacent_sims,
                window_coherences=window_coherences,
                second_derivs=second_derivs,
            )
            
            if score > 0:
                candidates.append(SplitCandidate(
                    position=i,
                    char_position=char_positions[i],
                    score=score,
                    reason=reason,
                    adjacent_similarity=adjacent_sims[i],
                    coherence_drop=(
                        window_coherences[i] - window_coherences[i + 1]
                        if i + 1 < len(window_coherences) else 0
                    ),
                    second_derivative=second_derivs[i] if i < len(second_derivs) else 0,
                ))
        
        # Select splits respecting size constraints
        selected = self._select_with_constraints(
            candidates=candidates,
            char_positions=char_positions,
            total_chars=char_positions[-1] if char_positions else 0,
        )
        
        return BoundaryResult(
            candidates=candidates,
            selected_positions=selected,
            method_scores={
                "adjacent_sims": adjacent_sims,
                "window_coherences": window_coherences,
                "second_derivatives": second_derivs,
            },
        )
    
    def _compute_second_derivatives(
        self, 
        adjacent_sims: list[float],
    ) -> list[float]:
        """
        Compute second derivative of similarity signal.
        
        Formula:
            Δsim(i) = sim(i, i+1) - sim(i-1, i)
            Δ²sim(i) = Δsim(i+1) - Δsim(i)
        
        Negative second derivative indicates topic shift acceleration.
        """
        if len(adjacent_sims) < 3:
            return []
        
        # First derivatives
        first_derivs = np.diff(adjacent_sims)
        
        # Second derivatives
        second_derivs = np.diff(first_derivs)
        
        return second_derivs.tolist()
    
    def _score_split_point(
        self,
        i: int,
        adjacent_sims: list[float],
        window_coherences: list[float],
        second_derivs: list[float],
    ) -> tuple[float, str]:
        """
        Score a potential split point combining multiple signals.
        
        Returns (score, reason) tuple.
        """
        score = 0.0
        reasons = []
        
        # Signal 1: Low adjacent similarity
        if adjacent_sims[i] < self.config.similarity_threshold:
            contribution = 1.0 - adjacent_sims[i]
            score += contribution
            reasons.append(f"low_sim({adjacent_sims[i]:.2f})")
        
        # Signal 2: Coherence drop
        if i + 1 < len(window_coherences):
            coherence_drop = window_coherences[i] - window_coherences[i + 1]
            if coherence_drop > 0.1:
                score += coherence_drop
                reasons.append(f"coh_drop({coherence_drop:.2f})")
        
        # Signal 3: Second derivative (inflection)
        if self.config.use_second_derivative and i < len(second_derivs):
            if second_derivs[i] < -self.config.second_derivative_threshold:
                contribution = abs(second_derivs[i])
                score += contribution
                reasons.append(f"inflection({second_derivs[i]:.2f})")
        
        return score, "+".join(reasons) if reasons else ""
    
    def _build_char_positions(self, sentences: list[str]) -> list[int]:
        """Build cumulative character positions."""
        positions = []
        pos = 0
        for s in sentences:
            pos += len(s)
            positions.append(pos)
        return positions
    
    def _select_with_constraints(
        self,
        candidates: list[SplitCandidate],
        char_positions: list[int],
        total_chars: int,
    ) -> list[int]:
        """
        Select split points respecting min/max chunk size.
        
        Uses greedy best-first selection with size constraints.
        """
        if not candidates:
            return []
        
        # Sort by score (descending)
        sorted_candidates = sorted(candidates, key=lambda x: x.score, reverse=True)
        
        selected = []
        last_pos = 0
        
        for cand in sorted_candidates:
            since_last = cand.char_position - last_pos
            remaining = total_chars - cand.char_position
            
            # Check size constraints
            if (since_last >= self.config.min_chunk_size and 
                remaining >= self.config.min_chunk_size):
                selected.append(cand.position)
                last_pos = cand.char_position
        
        # Sort by position for sequential processing
        return sorted(selected)


def find_optimal_split_in_range(
    embeddings: np.ndarray,
    start_idx: int,
    end_idx: int,
) -> int:
    """
    Find optimal split point within a range using local minima.
    
    Useful for splitting oversized chunks.
    """
    if end_idx - start_idx < 2:
        return (start_idx + end_idx) // 2
    
    range_embeddings = embeddings[start_idx:end_idx]
    sims = compute_adjacent_similarities(range_embeddings)
    
    if not sims:
        return (start_idx + end_idx) // 2
    
    # Find position with lowest similarity
    min_idx = int(np.argmin(sims))
    return start_idx + min_idx
