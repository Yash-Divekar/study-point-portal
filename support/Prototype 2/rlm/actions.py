"""
RLM Action Execution.

Handles action candidate generation and execution.
"""

import numpy as np
from typing import Optional

from memory.models import Chunk
from utils.ids import generate_chunk_id, hash_text
from .types import RLMAction, RLMConfig, ActionCandidate
from .loss_components import get_chunk_coherence, compute_chunk_similarity
from utils.logging import get_logger

logger = get_logger("RLMActions")


class ActionExecutor:
    """
    Executes refinement actions on chunks.
    
    Actions:
    - SPLIT: Divide a chunk at optimal boundary
    - MERGE: Combine adjacent similar chunks
    - REEMBED: Recompute chunk embedding
    - BOUNDARY_ADJUST: Shift boundary between chunks
    """
    
    def __init__(
        self,
        config: Optional[RLMConfig] = None,
        embedding_fn=None,
    ):
        self.config = config or RLMConfig()
        self.embedding_fn = embedding_fn
    
    def find_candidates(
        self,
        chunks: list[Chunk],
    ) -> list[ActionCandidate]:
        """Find candidate actions based on chunk analysis."""
        candidates = []
        
        for i, chunk in enumerate(chunks):
            # Split candidates
            split_cand = self._check_split_candidate(chunk, i)
            if split_cand:
                candidates.append(split_cand)
            
            # Merge candidates
            if i < len(chunks) - 1:
                merge_cand = self._check_merge_candidate(
                    chunk, chunks[i + 1], i
                )
                if merge_cand:
                    candidates.append(merge_cand)
            
            # Reembed candidates
            reembed_cand = self._check_reembed_candidate(chunk, i)
            if reembed_cand:
                candidates.append(reembed_cand)
        
        # Sort by estimated gradient (best first)
        candidates.sort(key=lambda x: x.estimated_gradient, reverse=True)
        
        return candidates
    
    def _check_split_candidate(
        self,
        chunk: Chunk,
        idx: int,
    ) -> Optional[ActionCandidate]:
        """Check if chunk should be split."""
        size = len(chunk.text)
        coherence = get_chunk_coherence(chunk)
        
        if size > self.config.split_max_length:
            gradient = 0.10 * (size / self.config.split_max_length - 1)
            return ActionCandidate(
                action=RLMAction.SPLIT_CHUNK,
                target_indices=[idx],
                estimated_gradient=gradient,
                reason=f"Size {size} > {self.config.split_max_length}",
            )
        
        if size > self.config.split_max_length * 0.8 and coherence < self.config.split_min_coherence:
            gradient = 0.05 * (1.0 - coherence)
            return ActionCandidate(
                action=RLMAction.SPLIT_CHUNK,
                target_indices=[idx],
                estimated_gradient=gradient,
                reason=f"Low coherence ({coherence:.2f}) + large size",
            )
        
        return None
    
    def _check_merge_candidate(
        self,
        c1: Chunk,
        c2: Chunk,
        idx: int,
    ) -> Optional[ActionCandidate]:
        """Check if chunks should be merged."""
        combined_size = len(c1.text) + len(c2.text)
        
        if combined_size > self.config.merge_max_combined_size:
            return None
        
        sim = compute_chunk_similarity(c1, c2)
        
        if sim and sim > self.config.merge_min_similarity:
            gradient = 0.08 * (sim - self.config.merge_min_similarity)
            return ActionCandidate(
                action=RLMAction.MERGE_CHUNKS,
                target_indices=[idx, idx + 1],
                estimated_gradient=gradient,
                reason=f"High similarity ({sim:.2f})",
            )
        
        return None
    
    def _check_reembed_candidate(
        self,
        chunk: Chunk,
        idx: int,
    ) -> Optional[ActionCandidate]:
        """Check if chunk should be re-embedded."""
        if chunk.confidence < self.config.reembed_confidence_threshold:
            gradient = 0.03 * (1.0 - chunk.confidence)
            return ActionCandidate(
                action=RLMAction.REEMBED_CHUNK,
                target_indices=[idx],
                estimated_gradient=gradient,
                reason=f"Low confidence ({chunk.confidence:.2f})",
            )
        
        return None
    
    def execute(
        self,
        chunks: list[Chunk],
        candidate: ActionCandidate,
        doc_id: str,
    ) -> list[Chunk]:
        """Execute an action and return modified chunks."""
        new_chunks = list(chunks)
        
        if candidate.action == RLMAction.SPLIT_CHUNK:
            return self._execute_split(new_chunks, candidate.target_indices[0], doc_id)
        
        elif candidate.action == RLMAction.MERGE_CHUNKS:
            return self._execute_merge(new_chunks, candidate.target_indices, doc_id)
        
        elif candidate.action == RLMAction.REEMBED_CHUNK:
            return self._execute_reembed(new_chunks, candidate.target_indices[0])
        
        return new_chunks
    
    def _execute_split(
        self,
        chunks: list[Chunk],
        idx: int,
        doc_id: str,
    ) -> list[Chunk]:
        """Split a chunk."""
        target = chunks[idx]
        text = target.text
        
        # Find split point (middle sentence boundary)
        mid = len(text) // 2
        split_pos = text.rfind('. ', mid - 200, mid + 200)
        
        if split_pos < 0:
            split_pos = mid
        else:
            split_pos += 2
        
        text1 = text[:split_pos].strip()
        text2 = text[split_pos:].strip()
        
        if not text1 or not text2:
            return chunks
        
        # Create new chunks
        chunk1 = Chunk(
            chunk_id=generate_chunk_id(doc_id, target.parent_id, hash_text(text1), idx),
            parent_id=target.parent_id,
            title=f"Split 1: {target.title[:40]}",
            text=text1,
            embedding=self._get_embedding(text1) if self.embedding_fn else None,
            page_range=target.page_range,
            confidence=target.confidence,
            metadata={"creation_method": "split", "original_id": target.chunk_id},
        )
        
        chunk2 = Chunk(
            chunk_id=generate_chunk_id(doc_id, target.parent_id, hash_text(text2), idx + 1),
            parent_id=target.parent_id,
            title=f"Split 2: {target.title[:40]}",
            text=text2,
            embedding=self._get_embedding(text2) if self.embedding_fn else None,
            page_range=target.page_range,
            confidence=target.confidence,
            metadata={"creation_method": "split", "original_id": target.chunk_id},
        )
        
        new_chunks = chunks[:idx] + [chunk1, chunk2] + chunks[idx + 1:]
        return new_chunks
    
    def _execute_merge(
        self,
        chunks: list[Chunk],
        indices: list[int],
        doc_id: str,
    ) -> list[Chunk]:
        """Merge two adjacent chunks."""
        idx1, idx2 = indices
        c1, c2 = chunks[idx1], chunks[idx2]
        
        merged_text = c1.text + " " + c2.text
        page_range = (
            min(c1.page_range[0], c2.page_range[0]),
            max(c1.page_range[1], c2.page_range[1]),
        )
        
        merged = Chunk(
            chunk_id=generate_chunk_id(doc_id, c1.parent_id, hash_text(merged_text), idx1),
            parent_id=c1.parent_id or c2.parent_id,
            title=f"Merged: {c1.title[:30]}",
            text=merged_text,
            embedding=self._get_embedding(merged_text) if self.embedding_fn else None,
            page_range=page_range,
            confidence=(c1.confidence + c2.confidence) / 2,
            metadata={"creation_method": "merge", "source_ids": [c1.chunk_id, c2.chunk_id]},
        )
        
        new_chunks = chunks[:idx1] + [merged] + chunks[idx2 + 1:]
        return new_chunks
    
    def _execute_reembed(
        self,
        chunks: list[Chunk],
        idx: int,
    ) -> list[Chunk]:
        """Re-embed a chunk."""
        if not self.embedding_fn:
            return chunks
        
        target = chunks[idx]
        new_embedding = self._get_embedding(target.text)
        
        new_chunk = Chunk(
            chunk_id=target.chunk_id,
            parent_id=target.parent_id,
            title=target.title,
            text=target.text,
            embedding=new_embedding,
            page_range=target.page_range,
            confidence=target.confidence * 1.1,  # Boost confidence
            metadata={**target.metadata, "reembedded": True},
        )
        
        new_chunks = list(chunks)
        new_chunks[idx] = new_chunk
        return new_chunks
    
    def _get_embedding(self, text: str) -> Optional[list[float]]:
        """Get embedding using embedding function."""
        if self.embedding_fn:
            emb = self.embedding_fn(text)
            return emb.tolist() if hasattr(emb, 'tolist') else emb
        return None
