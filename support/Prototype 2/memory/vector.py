"""
FAISS-based vector store for embedding storage and retrieval.
Provides similarity search capabilities for semantic retrieval.
"""

import numpy as np
import faiss
from pathlib import Path
from typing import Optional
import json

from utils.logging import get_logger


logger = get_logger("VectorStore")


class VectorStore:
    """
    FAISS-based vector store for chunk embeddings.
    """
    
    def __init__(
        self,
        index_path: str,
        dimension: int = 384,
        index_type: str = "Flat",
    ):
        """
        Initialize the vector store.
        
        Args:
            index_path: Path to store FAISS index
            dimension: Embedding dimension
            index_type: Type of FAISS index (Flat, IVF)
        """
        self.index_path = Path(index_path)
        self.dimension = dimension
        self.index_type = index_type
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Mapping from chunk_id to index position
        self.id_to_idx: dict[str, int] = {}
        self.idx_to_id: dict[int, str] = {}
        self.metadata_path = self.index_path.with_suffix(".meta.json")
        
        # Load or create index
        self._load_or_create_index()
        logger.info(f"VectorStore initialized with {self.index.ntotal} vectors")
    
    def _load_or_create_index(self) -> None:
        """Load existing index or create new one."""
        if self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            self._load_metadata()
            logger.info(f"Loaded existing index from {self.index_path}")
        else:
            self._create_index()
            logger.info(f"Created new {self.index_type} index")
    
    def _create_index(self) -> None:
        """Create a new FAISS index."""
        if self.index_type == "Flat":
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        elif self.index_type == "IVF":
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        else:
            raise ValueError(f"Unknown index type: {self.index_type}")
    
    def _load_metadata(self) -> None:
        """Load ID mappings from metadata file."""
        if self.metadata_path.exists():
            with open(self.metadata_path, "r") as f:
                data = json.load(f)
                self.id_to_idx = data.get("id_to_idx", {})
                self.idx_to_id = {int(k): v for k, v in data.get("idx_to_id", {}).items()}
    
    def _save_metadata(self) -> None:
        """Save ID mappings to metadata file."""
        with open(self.metadata_path, "w") as f:
            json.dump({
                "id_to_idx": self.id_to_idx,
                "idx_to_id": {str(k): v for k, v in self.idx_to_id.items()},
            }, f)
    
    def add_embeddings(
        self,
        chunk_ids: list[str],
        embeddings: list[list[float]],
    ) -> None:
        """
        Add embeddings to the index.
        
        Args:
            chunk_ids: List of chunk identifiers
            embeddings: List of embedding vectors
        """
        if not chunk_ids or not embeddings:
            return
        
        # Convert to numpy array and normalize
        vectors = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(vectors)
        
        # Add to index
        start_idx = self.index.ntotal
        self.index.add(vectors)
        
        # Update mappings
        for i, chunk_id in enumerate(chunk_ids):
            idx = start_idx + i
            self.id_to_idx[chunk_id] = idx
            self.idx_to_id[idx] = chunk_id
        
        self._save()
        logger.debug(f"Added {len(chunk_ids)} embeddings to index")
    
    def search(
        self,
        query_embedding: list[float],
        k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of results to return
            
        Returns:
            List of (chunk_id, similarity_score) tuples
        """
        if self.index.ntotal == 0:
            return []
        
        # Normalize query
        query = np.array([query_embedding], dtype=np.float32)
        faiss.normalize_L2(query)
        
        # Search
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query, k)
        
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx in self.idx_to_id:
                chunk_id = self.idx_to_id[idx]
                results.append((chunk_id, float(dist)))
        
        return results
    
    def get_embedding(self, chunk_id: str) -> Optional[list[float]]:
        """
        Get embedding for a specific chunk.
        
        Args:
            chunk_id: Chunk identifier
            
        Returns:
            Embedding vector or None if not found
        """
        if chunk_id not in self.id_to_idx:
            return None
        
        idx = self.id_to_idx[chunk_id]
        vector = self.index.reconstruct(idx)
        return vector.tolist()
    
    def update_embedding(
        self,
        chunk_id: str,
        embedding: list[float],
    ) -> None:
        """
        Update embedding for a chunk.
        Note: FAISS Flat index doesn't support in-place updates,
        so we track the latest version.
        
        Args:
            chunk_id: Chunk identifier
            embedding: New embedding vector
        """
        # For Flat index, we add new and update mapping
        # Old vectors remain but are orphaned
        vector = np.array([embedding], dtype=np.float32)
        faiss.normalize_L2(vector)
        
        new_idx = self.index.ntotal
        self.index.add(vector)
        
        # Update mappings
        old_idx = self.id_to_idx.get(chunk_id)
        if old_idx is not None:
            del self.idx_to_id[old_idx]
        
        self.id_to_idx[chunk_id] = new_idx
        self.idx_to_id[new_idx] = chunk_id
        
        self._save()
        logger.debug(f"Updated embedding for chunk {chunk_id}")
    
    def _save(self) -> None:
        """Save index and metadata to disk."""
        faiss.write_index(self.index, str(self.index_path))
        self._save_metadata()
    
    def rebuild_index(self) -> None:
        """
        Rebuild index to reclaim space from orphaned vectors.
        Expensive operation - use sparingly.
        """
        if not self.id_to_idx:
            return
        
        # Collect valid vectors
        valid_ids = list(self.id_to_idx.keys())
        valid_vectors = []
        
        for chunk_id in valid_ids:
            idx = self.id_to_idx[chunk_id]
            vector = self.index.reconstruct(idx)
            valid_vectors.append(vector)
        
        # Create new index
        self._create_index()
        
        # Re-add all valid vectors
        vectors = np.array(valid_vectors, dtype=np.float32)
        self.index.add(vectors)
        
        # Rebuild mappings
        self.id_to_idx = {}
        self.idx_to_id = {}
        for i, chunk_id in enumerate(valid_ids):
            self.id_to_idx[chunk_id] = i
            self.idx_to_id[i] = chunk_id
        
        self._save()
        logger.info(f"Rebuilt index with {len(valid_ids)} vectors")
    
    @property
    def count(self) -> int:
        """Get number of vectors in index."""
        return len(self.id_to_idx)
