"""
Hybrid Retriever for Graph-RLM.

This module combines vector similarity search with graph traversal.
Single Responsibility: Retrieve relevant context for queries.
"""

from dataclasses import dataclass

from rich.console import Console

from graph_rlm.storage.vector_store import VectorStore
from graph_rlm.storage.graph_store import GraphStore, GraphNode
from graph_rlm.config.settings import settings

console = Console()


@dataclass
class RetrievalResult:
    """
    Result of a hybrid retrieval query.
    
    Attributes:
        query: The original query string.
        chunks: List of relevant text chunks.
        context: Formatted context string for LLM.
        sources: Source references.
    """
    query: str
    chunks: list[dict]
    context: str
    sources: list[str]


class HybridRetriever:
    """
    Combines vector search with graph neighborhood expansion.
    
    First retrieves top-k similar chunks via vector search, then
    expands context by traversing graph neighbors.
    
    Example:
        retriever = HybridRetriever(vector_store, graph_store)
        result = retriever.retrieve("What is photosynthesis?")
        print(result.context)
    """
    
    def __init__(
        self,
        vector_store: VectorStore,
        graph_store: GraphStore,
        top_k: int | None = None,
        neighbor_depth: int | None = None,
    ) -> None:
        """
        Initialize the hybrid retriever.
        
        Args:
            vector_store: Vector database for similarity search.
            graph_store: Graph database for relationship traversal.
            top_k: Number of vector search results.
            neighbor_depth: Graph traversal depth.
        """
        self.vector_store = vector_store
        self.graph_store = graph_store
        self.top_k = top_k or settings.top_k_results
        self.neighbor_depth = neighbor_depth or settings.graph_neighbor_depth
    
    def retrieve(self, query: str) -> RetrievalResult:
        """
        Retrieve relevant context for a query.
        
        1. Vector search for similar chunks.
        2. Expand context with graph neighbors (prev/next chunks).
        3. Format context for LLM consumption.
        
        Args:
            query: The user's question.
            
        Returns:
            RetrievalResult with formatted context.
        """
        # Step 1: Vector similarity search
        vector_results = self.vector_store.query(query, top_k=self.top_k)
        
        if not vector_results:
            return RetrievalResult(
                query=query,
                chunks=[],
                context="No relevant information found.",
                sources=[],
            )
        
        # Step 2: Expand with graph neighbors
        expanded_chunks = self._expand_with_neighbors(vector_results)
        
        # Step 3: Format context
        context = self._format_context(expanded_chunks)
        sources = self._extract_sources(expanded_chunks)
        
        return RetrievalResult(
            query=query,
            chunks=expanded_chunks,
            context=context,
            sources=sources,
        )
    
    def _expand_with_neighbors(
        self, vector_results: list[dict]
    ) -> list[dict]:
        """
        Expand vector results with graph neighbors.
        
        Attempts to find prev/next chunks for better context.
        
        Args:
            vector_results: Results from vector search.
            
        Returns:
            Expanded list of chunks with neighbor context.
        """
        seen_ids = set()
        expanded = []
        
        for result in vector_results:
            chunk_id = result["id"]
            
            if chunk_id in seen_ids:
                continue
            seen_ids.add(chunk_id)
            
            # Add the main chunk
            expanded.append({
                "id": chunk_id,
                "text": result["text"],
                "metadata": result["metadata"],
                "distance": result.get("distance", 0),
                "source": "vector_search",
            })
            
            # Get graph neighbors
            neighbors = self.graph_store.get_neighbors(
                chunk_id,
                depth=self.neighbor_depth,
                edge_types=["next"],  # Focus on sequential neighbors
            )
            
            for neighbor in neighbors:
                if neighbor.id in seen_ids:
                    continue
                seen_ids.add(neighbor.id)
                
                expanded.append({
                    "id": neighbor.id,
                    "text": neighbor.content,
                    "metadata": neighbor.metadata,
                    "distance": None,
                    "source": "graph_expansion",
                })
        
        # Sort by chunk index if available
        expanded.sort(
            key=lambda x: x["metadata"].get("chunk_index", 999)
        )
        
        return expanded
    
    def _format_context(self, chunks: list[dict]) -> str:
        """
        Format chunks into a context string for the LLM.
        
        Args:
            chunks: List of chunk dictionaries.
            
        Returns:
            Formatted context string.
        """
        if not chunks:
            return "No relevant context available."
        
        parts = []
        for i, chunk in enumerate(chunks, 1):
            source_tag = "[Graph]" if chunk["source"] == "graph_expansion" else ""
            parts.append(f"[Chunk {i}]{source_tag}\n{chunk['text']}")
        
        return "\n\n---\n\n".join(parts)
    
    def _extract_sources(self, chunks: list[dict]) -> list[str]:
        """
        Extract source references from chunks.
        
        Args:
            chunks: List of chunk dictionaries.
            
        Returns:
            List of source identifiers.
        """
        sources = set()
        for chunk in chunks:
            source_id = chunk["metadata"].get("source_id", "")
            if source_id:
                sources.add(source_id)
        return list(sources)
