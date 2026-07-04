"""
Vector Store wrapper for Graph-RLM.

This module provides a clean abstraction over ChromaDB for vector storage.
Single Responsibility: Store and retrieve text embeddings.
"""

from pathlib import Path
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer
from rich.console import Console

from graph_rlm.config.settings import settings
from graph_rlm.utils.helpers import ensure_directory

console = Console()


class VectorStore:
    """
    Vector database abstraction using ChromaDB.
    
    Provides methods for adding documents and querying by similarity.
    Uses local embeddings via SentenceTransformers to avoid API costs.
    
    Example:
        store = VectorStore()
        store.add(texts=["Hello world"], ids=["doc1"])
        results = store.query("greeting", top_k=5)
    """
    
    COLLECTION_NAME = "graph_rlm_chunks"
    
    def __init__(
        self,
        persist_dir: Path | None = None,
        embedding_model: str | None = None,
    ) -> None:
        """
        Initialize the vector store.
        
        Args:
            persist_dir: Directory for persistent storage.
            embedding_model: HuggingFace model for embeddings.
        """
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.embedding_model_name = embedding_model or settings.embedding_model
        
        ensure_directory(self.persist_dir)
        
        # Initialize ChromaDB with PersistentClient (new API for v1.x)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
        )
        
        # Get or create collection
        self._collection = self._client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        
        # Initialize embedding model (lazy load)
        self._embedder: SentenceTransformer | None = None
    
    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load the embedding model."""
        if self._embedder is None:
            console.print(
                f"[dim]Loading embedding model: {self.embedding_model_name}[/dim]"
            )
            self._embedder = SentenceTransformer(self.embedding_model_name)
        return self._embedder
    
    def add(
        self,
        texts: list[str],
        ids: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """
        Add texts to the vector store.
        
        Args:
            texts: List of text strings to embed and store.
            ids: Unique identifiers for each text.
            metadatas: Optional metadata for each text.
        """
        if not texts:
            return
        
        # Generate embeddings locally
        embeddings = self.embedder.encode(texts).tolist()
        
        self._collection.add(
            documents=texts,
            embeddings=embeddings,
            ids=ids,
            metadatas=metadatas or [{} for _ in texts],
        )
    
    def query(
        self,
        query_text: str,
        top_k: int | None = None,
        where: dict | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query the vector store for similar documents.
        
        Args:
            query_text: The query string.
            top_k: Number of results to return.
            where: Optional filter conditions.
            
        Returns:
            List of results with 'id', 'text', 'metadata', 'distance'.
        """
        top_k = top_k or settings.top_k_results
        
        # Generate query embedding
        query_embedding = self.embedder.encode([query_text]).tolist()
        
        results = self._collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        
        # Format results
        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })
        
        return formatted
    
    def get_by_id(self, doc_id: str) -> dict[str, Any] | None:
        """
        Retrieve a document by its ID.
        
        Args:
            doc_id: The document ID.
            
        Returns:
            Document data or None if not found.
        """
        result = self._collection.get(
            ids=[doc_id],
            include=["documents", "metadatas"],
        )
        
        if not result["ids"]:
            return None
        
        return {
            "id": result["ids"][0],
            "text": result["documents"][0],
            "metadata": result["metadatas"][0],
        }
    
    @property
    def count(self) -> int:
        """Number of documents in the store."""
        return self._collection.count()
    
    def clear(self) -> None:
        """Remove all documents from the store."""
        self._client.delete_collection(self.COLLECTION_NAME)
        self._collection = self._client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
