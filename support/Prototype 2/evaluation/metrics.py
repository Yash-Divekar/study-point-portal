"""
Chunk Quality Metrics - Core Evaluation.

Provides comprehensive chunk quality assessment.
"""

import time
import numpy as np
from typing import Optional

from memory.models import Chunk, OCRBlock
from .types import EvaluationResult, ChunkMetrics, MetricLevel, classify_quality
from utils.logging import get_logger

logger = get_logger("Metrics")


class ChunkQualityMetrics:
    """
    Evaluator for chunk quality metrics.
    
    Metrics computed:
    - Intra-chunk coherence: Semantic unity within chunks
    - Inter-chunk separation: Distinctiveness between chunks
    - Size regularity: Uniformity of chunk sizes
    - Coverage ratio: Text coverage completeness
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model_name = model_name
        self.model = None
        self._initialized = False
    
    def _lazy_init(self) -> None:
        """Lazy initialization."""
        if self._initialized:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self._initialized = True
        except Exception as e:
            logger.warning(f"Model load failed: {e}")
            self._initialized = True
    
    def evaluate(
        self,
        doc_id: str,
        chunks: list[Chunk],
        source_blocks: Optional[list[OCRBlock]] = None,
        reference_boundaries: Optional[list[int]] = None,
    ) -> EvaluationResult:
        """
        Evaluate chunk quality.
        
        Args:
            doc_id: Document identifier
            chunks: List of chunks to evaluate
            source_blocks: Original OCR blocks (for coverage)
            reference_boundaries: Ground truth boundaries (if available)
        """
        start_time = time.time()
        self._lazy_init()
        
        if not chunks:
            return EvaluationResult(doc_id=doc_id, chunk_count=0)
        
        # Compute metrics
        coherence = self._compute_intra_coherence(chunks)
        separation = self._compute_inter_separation(chunks)
        size_cv = self._compute_size_cv(chunks)
        coverage = self._compute_coverage(chunks, source_blocks)
        
        # Compute overall score (weighted combination)
        overall = self._compute_overall(coherence, separation, size_cv, coverage)
        
        # Classify quality
        quality_level = self._classify_overall(overall)
        
        eval_time = (time.time() - start_time) * 1000
        
        return EvaluationResult(
            doc_id=doc_id,
            chunk_count=len(chunks),
            intra_chunk_coherence=coherence,
            inter_chunk_separation=separation,
            size_coefficient_variation=size_cv,
            coverage_ratio=coverage,
            overall_score=overall,
            quality_level=quality_level,
            evaluation_time_ms=eval_time,
        )
    
    def evaluate_chunks(self, chunks: list[Chunk]) -> list[ChunkMetrics]:
        """Evaluate individual chunks."""
        self._lazy_init()
        
        results = []
        for chunk in chunks:
            coherence = self._get_chunk_coherence(chunk)
            sentences = chunk.text.split('. ')
            
            results.append(ChunkMetrics(
                chunk_id=chunk.chunk_id,
                coherence=coherence,
                size=len(chunk.text),
                sentence_count=len(sentences),
                avg_sentence_length=len(chunk.text) / max(1, len(sentences)),
                confidence=chunk.confidence,
            ))
        
        return results
    
    def _compute_intra_coherence(self, chunks: list[Chunk]) -> float:
        """
        Compute average intra-chunk coherence.
        
        For each chunk, compute mean pairwise sentence similarity.
        Return average across all chunks.
        """
        coherences = []
        
        for chunk in chunks:
            coh = self._get_chunk_coherence(chunk)
            coherences.append(coh)
        
        return float(np.mean(coherences)) if coherences else 0.0
    
    def _get_chunk_coherence(self, chunk: Chunk) -> float:
        """
        Compute coherence score for a chunk from text.
        
        Uses sentence embeddings to measure semantic unity.
        """
        # Try metadata first (if pre-computed)
        if chunk.metadata and "quality" in chunk.metadata:
            q = chunk.metadata["quality"]
            if isinstance(q, dict) and "coherence_score" in q:
                return q["coherence_score"]
        
        # Compute from text if model is available
        if self.model is not None:
            return self._compute_text_coherence(chunk.text)
        
        # Fallback to confidence
        return max(chunk.confidence, 0.5)
    
    def _compute_text_coherence(self, text: str) -> float:
        """Compute coherence from text using sentence embeddings."""
        import re
        
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        if len(sentences) < 2:
            return 0.85  # Single sentence is inherently coherent
        
        if len(sentences) > 20:
            # Sample for efficiency
            step = len(sentences) // 20
            sentences = sentences[::step][:20]
        
        try:
            # Compute sentence embeddings
            embeddings = self.model.encode(sentences)
            
            # Mean adjacent similarity
            similarities = []
            for i in range(len(embeddings) - 1):
                e1, e2 = embeddings[i], embeddings[i + 1]
                n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
                if n1 > 0 and n2 > 0:
                    sim = np.dot(e1, e2) / (n1 * n2)
                    similarities.append(max(0, sim))  # Clamp negative
            
            return float(np.mean(similarities)) if similarities else 0.7
        except Exception:
            return 0.6
    
    def _compute_inter_separation(self, chunks: list[Chunk]) -> float:
        """
        Compute inter-chunk separation.
        
        Measures how distinct adjacent chunks are.
        separation = 1 - mean(adjacent_similarities)
        """
        if len(chunks) < 2:
            return 1.0
        
        similarities = []
        for i in range(len(chunks) - 1):
            if chunks[i].embedding and chunks[i + 1].embedding:
                e1 = np.array(chunks[i].embedding)
                e2 = np.array(chunks[i + 1].embedding)
                
                n1, n2 = np.linalg.norm(e1), np.linalg.norm(e2)
                if n1 > 0 and n2 > 0:
                    sim = np.dot(e1, e2) / (n1 * n2)
                    similarities.append(sim)
        
        if not similarities:
            return 0.5
        
        return float(1.0 - np.mean(similarities))
    
    def _compute_size_cv(self, chunks: list[Chunk]) -> float:
        """
        Compute size coefficient of variation.
        
        CV = std(sizes) / mean(sizes)
        Lower is better (more uniform).
        """
        if len(chunks) < 2:
            return 0.0
        
        sizes = [len(c.text) for c in chunks]
        mean_size = np.mean(sizes)
        
        if mean_size == 0:
            return 0.0
        
        return float(np.std(sizes) / mean_size)
    
    def _compute_coverage(
        self,
        chunks: list[Chunk],
        source_blocks: Optional[list[OCRBlock]],
    ) -> float:
        """
        Compute text coverage ratio.
        
        coverage = total_chunk_text / total_source_text
        """
        if not source_blocks:
            return 1.0
        
        chunk_chars = sum(len(c.text) for c in chunks)
        source_chars = sum(len(b.text) for b in source_blocks if b.text)
        
        if source_chars == 0:
            return 1.0
        
        return min(1.0, chunk_chars / source_chars)
    
    def _compute_overall(
        self,
        coherence: float,
        separation: float,
        size_cv: float,
        coverage: float,
    ) -> float:
        """
        Compute weighted overall score.
        
        Weights:
        - Coherence: 0.35 (most important)
        - Separation: 0.25
        - Size regularity: 0.15 (inverted, lower CV is better)
        - Coverage: 0.25
        """
        # Invert size_cv (lower is better)
        size_score = max(0, 1.0 - size_cv)
        
        return (
            0.35 * coherence +
            0.25 * separation +
            0.15 * size_score +
            0.25 * coverage
        )
    
    def _classify_overall(self, score: float) -> MetricLevel:
        """Classify overall score."""
        if score >= 0.75:
            return MetricLevel.EXCELLENT
        elif score >= 0.65:
            return MetricLevel.GOOD
        elif score >= 0.50:
            return MetricLevel.ACCEPTABLE
        else:
            return MetricLevel.POOR
