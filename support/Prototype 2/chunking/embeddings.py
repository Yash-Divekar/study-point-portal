"""
Embedding Operations for Semantic Chunking.

Handles embedding computation, confidence weighting, and similarity calculations.
"""

import numpy as np
from typing import Optional
from utils.logging import get_logger

logger = get_logger("Embeddings")


class EmbeddingManager:
    """
    Manages embedding model and operations.
    
    Features:
    - Lazy initialization for memory efficiency
    - Batch processing for performance
    - Confidence-weighted embeddings for OCR integration
    
    Mathematical Foundation:
    - Confidence weighting: e_weighted[i] = e[i] * sqrt(c[i])
    - The sqrt provides gentle weighting (90% conf has ~0.95x weight)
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
        self._embedding_dim = 384  # MiniLM default
    
    def _lazy_init(self) -> None:
        """Lazy initialize the embedding model."""
        if self._initialized:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self._embedding_dim = self.model.get_sentence_embedding_dimension()
            self._initialized = True
            logger.info(f"Loaded embedding model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._initialized = True
    
    @property
    def embedding_dim(self) -> int:
        """Get embedding dimension."""
        return self._embedding_dim
    
    def get_embeddings(
        self,
        texts: list[str],
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Get embeddings for multiple texts.
        
        Args:
            texts: List of texts to embed
            normalize: Whether to L2-normalize embeddings
            
        Returns:
            Array of shape (n_texts, embedding_dim)
        """
        self._lazy_init()
        
        if not texts:
            return np.zeros((0, self._embedding_dim))
        
        if self.model is None:
            return np.zeros((len(texts), self._embedding_dim))
        
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=normalize,
        )
        return embeddings
    
    def get_embedding(self, text: str, normalize: bool = True) -> np.ndarray:
        """Get embedding for a single text."""
        self._lazy_init()
        
        if self.model is None:
            return np.zeros(self._embedding_dim)
        
        embedding = self.model.encode(text, normalize_embeddings=normalize)
        return embedding
    
    def apply_confidence_weighting(
        self,
        embeddings: np.ndarray,
        confidences: list[float],
    ) -> np.ndarray:
        """
        Apply confidence weighting to embeddings.
        
        Formula: e_weighted[i] = e[i] * sqrt(c[i])
        
        Rationale:
        - sqrt provides gentle weighting curve
        - High confidence (0.95) → weight 0.975
        - Low confidence (0.5) → weight 0.707
        - Maintains relative importance without over-penalizing
        """
        if len(confidences) != len(embeddings):
            return embeddings
        
        # Use sqrt for gentle weighting
        weights = np.sqrt(np.array(confidences)).reshape(-1, 1)
        weighted = embeddings * weights
        
        # Re-normalize to unit sphere
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)  # Prevent division by zero
        weighted = weighted / norms
        
        return weighted


def compute_pairwise_similarities(embeddings: np.ndarray) -> np.ndarray:
    """
    Compute pairwise cosine similarities.
    
    Args:
        embeddings: Array of shape (n, dim), assumed normalized
        
    Returns:
        Similarity matrix of shape (n, n)
    """
    if len(embeddings) < 2:
        return np.ones((len(embeddings), len(embeddings)))
    
    # For normalized vectors, cosine similarity = dot product
    return embeddings @ embeddings.T


def compute_adjacent_similarities(embeddings: np.ndarray) -> list[float]:
    """
    Compute similarities between adjacent embeddings.
    
    Returns list of length n-1 where result[i] = sim(emb[i], emb[i+1])
    """
    if len(embeddings) < 2:
        return []
    
    similarities = []
    for i in range(len(embeddings) - 1):
        sim = float(np.dot(embeddings[i], embeddings[i + 1]))
        similarities.append(sim)
    
    return similarities


def compute_window_coherence(
    embeddings: np.ndarray,
    window_size: int = 3,
) -> list[float]:
    """
    Compute sliding window coherence at each position.
    
    Formula:
        C_window(i) = mean(cos(e_j, e_k)) for j,k in [i-W/2, i+W/2]
    
    This is more robust than adjacent-only similarity as it considers
    local context and smooths noise.
    
    Args:
        embeddings: Normalized embeddings array
        window_size: Size of sliding window
        
    Returns:
        List of coherence scores per position
    """
    n = len(embeddings)
    if n < 2:
        return [1.0] * n
    
    half_window = window_size // 2
    coherences = []
    
    for i in range(n):
        start = max(0, i - half_window)
        end = min(n, i + half_window + 1)
        window_embs = embeddings[start:end]
        
        if len(window_embs) < 2:
            coherences.append(1.0)
            continue
        
        # Compute mean pairwise similarity
        sims = []
        for j in range(len(window_embs)):
            for k in range(j + 1, len(window_embs)):
                sim = np.dot(window_embs[j], window_embs[k])
                sims.append(sim)
        
        coherences.append(float(np.mean(sims)) if sims else 1.0)
    
    return coherences


def compute_chunk_embedding(
    sentence_embeddings: np.ndarray,
    confidences: Optional[list[float]] = None,
    method: str = "weighted_mean",
) -> np.ndarray:
    """
    Compute chunk embedding from sentence embeddings.
    
    Methods:
    - "mean": Simple average
    - "weighted_mean": Confidence-weighted average
    
    Args:
        sentence_embeddings: Array of sentence embeddings
        confidences: Optional confidence weights
        method: Aggregation method
        
    Returns:
        Single chunk embedding vector
    """
    if len(sentence_embeddings) == 0:
        return np.zeros(384)
    
    if len(sentence_embeddings) == 1:
        return sentence_embeddings[0]
    
    if method == "weighted_mean" and confidences:
        weights = np.array(confidences)
        weights = weights / (weights.sum() + 1e-8)
        embedding = np.average(sentence_embeddings, axis=0, weights=weights)
    else:
        embedding = np.mean(sentence_embeddings, axis=0)
    
    # Normalize
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm
    
    return embedding
