"""
Loss Component Calculations.

Individual loss functions for chunk quality assessment.
"""

import numpy as np
from typing import Optional

from memory.models import Chunk, OCRBlock
from .types import LossConfig
from utils.logging import get_logger

logger = get_logger("LossComponents")


def compute_coherence_loss(
    chunks: list[Chunk],
) -> float:
    """
    Compute coherence loss.
    
    L_coh = 1 - mean(chunk_coherences)
    
    Lower coherence scores → higher loss.
    """
    coherences = []
    
    for chunk in chunks:
        coh = get_chunk_coherence(chunk)
        coherences.append(min(max(coh, 0.0), 1.0))  # Clamp to [0, 1]
    
    if not coherences:
        return 0.5
    
    return float(max(0.0, min(1.0, 1.0 - np.mean(coherences))))


def compute_separation_loss(chunks: list[Chunk]) -> float:
    """
    Compute separation loss.
    
    L_sep = mean(adjacent_similarities)
    
    High similarity between adjacent chunks → high loss.
    """
    if len(chunks) < 2:
        return 0.0
    
    similarities = []
    
    for i in range(len(chunks) - 1):
        sim = compute_chunk_similarity(chunks[i], chunks[i + 1])
        if sim is not None:
            similarities.append(sim)
    
    if not similarities:
        return 0.5
    
    return float(np.mean(similarities))


def compute_size_regularity_loss(chunks: list[Chunk]) -> float:
    """
    Compute size regularity loss.
    
    L_size = CV(sizes) = std(sizes) / mean(sizes)
    
    High variance in sizes → high loss.
    """
    if len(chunks) < 2:
        return 0.0
    
    sizes = [len(c.text) for c in chunks]
    mean_size = np.mean(sizes)
    
    if mean_size == 0:
        return 0.0
    
    cv = float(np.std(sizes) / mean_size)
    return min(cv, 1.0)


def compute_hierarchy_loss(
    chunks: list[Chunk],
    config: Optional[LossConfig] = None,
) -> float:
    """
    Compute hierarchy loss.
    
    L_hier = α * orphan_ratio + β * fragmentation
    """
    if not chunks:
        return 0.0
    
    cfg = config or LossConfig()
    
    # Orphan ratio
    orphans = sum(1 for c in chunks if not c.parent_id)
    orphan_ratio = orphans / len(chunks)
    
    # Parent fragmentation
    parent_ids = set(c.parent_id for c in chunks if c.parent_id)
    parent_count = len(parent_ids)
    
    if parent_count > 0:
        avg_children = (len(chunks) - orphans) / parent_count
        fragmentation = 1.0 / (1.0 + avg_children)
    else:
        fragmentation = 0.5
    
    return float(
        cfg.orphan_weight * orphan_ratio +
        cfg.mismatch_weight * fragmentation
    )


def compute_overlap_loss(chunks: list[Chunk]) -> float:
    """
    Compute overlap loss.
    
    L_overlap = mean(Jaccard(adjacent_chunks))
    
    High word overlap → high loss (redundancy).
    """
    if len(chunks) < 2:
        return 0.0
    
    overlaps = []
    
    for i in range(len(chunks) - 1):
        words1 = set(chunks[i].text.lower().split())
        words2 = set(chunks[i + 1].text.lower().split())
        
        if words1 and words2:
            intersection = len(words1 & words2)
            union = len(words1 | words2)
            overlap = intersection / union if union > 0 else 0.0
            overlaps.append(overlap)
    
    if not overlaps:
        return 0.0
    
    return float(np.mean(overlaps))


def get_chunk_coherence(chunk: Chunk) -> float:
    """Get coherence score for a chunk."""
    if chunk.metadata and "quality" in chunk.metadata:
        q = chunk.metadata["quality"]
        if isinstance(q, dict) and "coherence_score" in q:
            return q["coherence_score"]
    return chunk.confidence


def compute_chunk_similarity(c1: Chunk, c2: Chunk) -> Optional[float]:
    """Compute similarity between two chunks."""
    if not c1.embedding or not c2.embedding:
        return None
    
    e1 = np.array(c1.embedding)
    e2 = np.array(c2.embedding)
    
    n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
    if n1 > 0 and n2 > 0:
        return float(np.dot(e1, e2) / (n1 * n2))
    
    return None


def compute_chunk_size_penalty(
    chunk: Chunk,
    target_size: int = 500,
) -> float:
    """Compute size penalty for a chunk."""
    size = len(chunk.text)
    deviation = abs(size - target_size) / target_size
    return float(min(deviation, 1.0))


def estimate_action_gradient(
    chunks: list[Chunk],
    action_type: str,
    target_idx: int,
    config: Optional[LossConfig] = None,
) -> float:
    """
    Estimate loss gradient for a potential action.
    
    Returns expected loss reduction (positive = improvement).
    """
    cfg = config or LossConfig()
    
    if action_type == "split":
        target = chunks[target_idx]
        size = len(target.text)
        coherence = get_chunk_coherence(target)
        
        if size > cfg.target_chunk_size * 1.5 and coherence < 0.6:
            return 0.1
        elif size > cfg.target_chunk_size * 2:
            return 0.05
        return -0.02
    
    elif action_type == "merge":
        if target_idx >= len(chunks) - 1:
            return -0.05
        
        c1, c2 = chunks[target_idx], chunks[target_idx + 1]
        combined = len(c1.text) + len(c2.text)
        
        if combined < cfg.target_chunk_size:
            sim = compute_chunk_similarity(c1, c2)
            if sim and sim > 0.7:
                return 0.08
        return -0.03
    
    elif action_type == "reembed":
        target = chunks[target_idx]
        if target.confidence < 0.6:
            return 0.05
        return 0.0
    
    return 0.0
