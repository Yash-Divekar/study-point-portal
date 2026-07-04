"""
Chunking Package - Semantic Document Chunking.

Provides modular chunking with:
- Configuration management
- Embedding operations
- Boundary detection
- Chunk creation
"""

from .config import ChunkingConfig, TextSegment, ChunkQuality, SplitCandidate
from .embeddings import EmbeddingManager, compute_chunk_embedding
from .boundaries import BoundaryDetector, BoundaryResult
from .semantic import SemanticChunker
from .hierarchy import HierarchyBuilder

__all__ = [
    # Main classes
    "SemanticChunker",
    "HierarchyBuilder",
    
    # Configuration
    "ChunkingConfig",
    "TextSegment",
    "ChunkQuality",
    "SplitCandidate",
    
    # Components
    "EmbeddingManager",
    "BoundaryDetector",
    "BoundaryResult",
    "compute_chunk_embedding",
]
