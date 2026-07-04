"""
Coherence Scorer - Text Coherence Analysis.

Implements coherence scoring using sentence embeddings.
"""

import numpy as np
from typing import Optional
from dataclasses import dataclass

from .types import CoherenceProfile
from utils.logging import get_logger

logger = get_logger("CoherenceScorer")


class CoherenceScorer:
    """
    Coherence scoring using sentence embeddings.
    
    Implements local and global coherence metrics:
    - Local: Adjacent sentence similarity
    - Global: Mean pairwise similarity
    
    Mathematical Foundation:
        Local coherence at position i:
            C_local(i) = cos(e_i, e_{i+1})
        
        Global coherence:
            C_global = (2 / n(n-1)) * Σ_{i<j} cos(e_i, e_j)
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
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
            logger.info(f"Loaded model: {self.model_name}")
        except Exception as e:
            logger.warning(f"Model load failed: {e}")
            self._initialized = True
    
    def score_chunk(self, text: str) -> float:
        """
        Compute coherence score for a chunk of text.
        
        Returns value in [0, 1], higher = more coherent.
        """
        profile = self.analyze(text)
        return profile.global_coherence
    
    def analyze(
        self,
        text: str,
        window_size: int = 3,
    ) -> CoherenceProfile:
        """
        Full coherence analysis of text.
        
        Returns CoherenceProfile with:
        - Local coherence scores per position
        - Global coherence score
        - Statistics
        """
        self._lazy_init()
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if len(sentences) < 2:
            return CoherenceProfile(
                sentence_count=len(sentences),
                global_coherence=1.0,
                mean_local=1.0,
            )
        
        # Get embeddings
        embeddings = self._get_embeddings(sentences)
        
        # Compute local coherence (adjacent similarity)
        local_scores = []
        for i in range(len(embeddings) - 1):
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))
            local_scores.append(sim)
        
        # Compute global coherence (mean pairwise)
        pairwise_sims = []
        for i in range(len(embeddings)):
            for j in range(i + 1, len(embeddings)):
                sim = float(np.dot(embeddings[i], embeddings[j]))
                pairwise_sims.append(sim)
        
        global_coh = float(np.mean(pairwise_sims)) if pairwise_sims else 1.0
        
        return CoherenceProfile(
            sentence_count=len(sentences),
            local_coherence_scores=local_scores,
            global_coherence=global_coh,
            mean_local=float(np.mean(local_scores)) if local_scores else 1.0,
            std_local=float(np.std(local_scores)) if local_scores else 0.0,
            min_local=float(np.min(local_scores)) if local_scores else 1.0,
        )
    
    def compute_window_coherence(
        self,
        embeddings: np.ndarray,
        window_size: int = 3,
    ) -> list[float]:
        """
        Compute sliding window coherence.
        
        More robust than adjacent-only as it considers local context.
        """
        n = len(embeddings)
        if n < 2:
            return [1.0] * n
        
        half_w = window_size // 2
        coherences = []
        
        for i in range(n):
            start = max(0, i - half_w)
            end = min(n, i + half_w + 1)
            window = embeddings[start:end]
            
            if len(window) < 2:
                coherences.append(1.0)
                continue
            
            # Mean pairwise similarity in window
            sims = []
            for j in range(len(window)):
                for k in range(j + 1, len(window)):
                    sims.append(float(np.dot(window[j], window[k])))
            
            coherences.append(float(np.mean(sims)) if sims else 1.0)
        
        return coherences
    
    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences."""
        import re
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if len(s.strip()) > 10]
    
    def _get_embeddings(self, texts: list[str]) -> np.ndarray:
        """Get normalized embeddings."""
        if self.model is None or not texts:
            return np.zeros((len(texts), 384))
        
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )


def compute_depth_scores(similarities: list[float]) -> list[float]:
    """
    Compute TextTiling depth scores.
    
    Depth at position i measures how much the similarity at i
    is a local minimum compared to peaks on either side.
    
    Formula:
        depth(i) = (peak_left - sim(i)) + (peak_right - sim(i))
    """
    if len(similarities) < 3:
        return [0.0] * len(similarities)
    
    depths = []
    
    for i in range(len(similarities)):
        # Find left peak
        left_peak = similarities[i]
        for j in range(i - 1, -1, -1):
            if similarities[j] > left_peak:
                left_peak = similarities[j]
            else:
                break
        
        # Find right peak
        right_peak = similarities[i]
        for j in range(i + 1, len(similarities)):
            if similarities[j] > right_peak:
                right_peak = similarities[j]
            else:
                break
        
        depth = (left_peak - similarities[i]) + (right_peak - similarities[i])
        depths.append(depth)
    
    return depths
