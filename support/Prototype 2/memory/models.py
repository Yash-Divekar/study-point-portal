"""
Data models for the LMS Document Intelligence System.
Defines typed dataclasses for all core entities.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime
import json


@dataclass
class OCRBlock:
    """
    Represents a single OCR-extracted block from a document page.
    
    Attributes:
        block_id: Unique identifier for the block
        page: Page number (1-indexed)
        block_type: Type of block (title, text, list, table, figure)
        text: Extracted text content
        bbox: Bounding box coordinates (x0, y0, x1, y1)
        ocr_confidence: OCR confidence score (0.0 to 1.0)
    """
    block_id: str
    page: int
    block_type: str
    text: str
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    ocr_confidence: float = 1.0
    
    # Alias for backward compatibility
    @property
    def confidence(self) -> float:
        return self.ocr_confidence
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "block_id": self.block_id,
            "page": self.page,
            "block_type": self.block_type,
            "text": self.text,
            "bbox": list(self.bbox),
            "ocr_confidence": self.ocr_confidence,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "OCRBlock":
        """Create from dictionary."""
        return cls(
            block_id=data["block_id"],
            page=data["page"],
            block_type=data["block_type"],
            text=data["text"],
            bbox=tuple(data.get("bbox", (0, 0, 0, 0))),
            ocr_confidence=data.get("ocr_confidence", 1.0),
        )


@dataclass
class Chunk:
    """
    Represents a semantic chunk of document content.
    
    Attributes:
        chunk_id: Unique identifier for the chunk
        parent_id: ID of parent chunk/section (None for root)
        title: Title or heading for the chunk
        text: Text content of the chunk
        embedding: Vector embedding of the chunk
        page_range: Start and end page numbers
        confidence: Overall confidence score
        versions: List of version history entries
        llm_views: LLM-generated auxiliary views (summary, keywords, etc.)
        metadata: Additional metadata for research tracking
    """
    chunk_id: str
    parent_id: Optional[str]
    title: str
    text: str
    embedding: list[float]
    page_range: tuple[int, int]
    confidence: float
    versions: list = field(default_factory=list)
    llm_views: Optional[dict] = None
    metadata: Optional[dict] = None
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "chunk_id": self.chunk_id,
            "parent_id": self.parent_id,
            "title": self.title,
            "text": self.text,
            "embedding": self.embedding,
            "page_range": list(self.page_range),
            "confidence": self.confidence,
            "versions": self.versions,
            "llm_views": self.llm_views,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        """Create from dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            parent_id=data.get("parent_id"),
            title=data["title"],
            text=data["text"],
            embedding=data["embedding"],
            page_range=tuple(data["page_range"]),
            confidence=data["confidence"],
            versions=data.get("versions", []),
            llm_views=data.get("llm_views"),
        )
    
    def add_version(self, text: str, reason: str) -> None:
        """Add a new version entry."""
        self.versions.append({
            "timestamp": datetime.now().isoformat(),
            "text": text,
            "reason": reason,
        })


@dataclass
class HierarchyNode:
    """
    Represents a node in the document hierarchy tree.
    
    Attributes:
        node_id: Unique identifier for the node
        parent_id: ID of parent node (None for root)
        level: Depth level in hierarchy (0 = root)
        title: Node title/heading
        node_type: Type of node (document, chapter, section, subsection, content)
        block_ids: List of OCR block IDs belonging to this node
        chunk_ids: List of chunk IDs belonging to this node
    """
    node_id: str
    parent_id: Optional[str]
    level: int
    title: str
    node_type: str
    block_ids: list[str] = field(default_factory=list)
    chunk_ids: list[str] = field(default_factory=list)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "node_id": self.node_id,
            "parent_id": self.parent_id,
            "level": self.level,
            "title": self.title,
            "node_type": self.node_type,
            "block_ids": self.block_ids,
            "chunk_ids": self.chunk_ids,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "HierarchyNode":
        """Create from dictionary."""
        return cls(
            node_id=data["node_id"],
            parent_id=data.get("parent_id"),
            level=data["level"],
            title=data["title"],
            node_type=data["node_type"],
            block_ids=data.get("block_ids", []),
            chunk_ids=data.get("chunk_ids", []),
        )


@dataclass
class Document:
    """
    Represents a processed document.
    
    Attributes:
        doc_id: Unique document identifier
        file_path: Original file path
        file_hash: Hash of file contents
        title: Document title
        total_pages: Total number of pages
        processed_at: Timestamp of processing
        blocks: List of OCR blocks
        chunks: List of semantic chunks
        hierarchy: Root hierarchy node ID
        metadata: Additional metadata
    """
    doc_id: str
    file_path: str
    file_hash: str
    title: str
    total_pages: int
    processed_at: str
    blocks: list[OCRBlock] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    hierarchy: Optional[str] = None
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "doc_id": self.doc_id,
            "file_path": self.file_path,
            "file_hash": self.file_hash,
            "title": self.title,
            "total_pages": self.total_pages,
            "processed_at": self.processed_at,
            "blocks": [b.to_dict() for b in self.blocks],
            "chunks": [c.to_dict() for c in self.chunks],
            "hierarchy": self.hierarchy,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "Document":
        """Create from dictionary."""
        return cls(
            doc_id=data["doc_id"],
            file_path=data["file_path"],
            file_hash=data["file_hash"],
            title=data["title"],
            total_pages=data["total_pages"],
            processed_at=data["processed_at"],
            blocks=[OCRBlock.from_dict(b) for b in data.get("blocks", [])],
            chunks=[Chunk.from_dict(c) for c in data.get("chunks", [])],
            hierarchy=data.get("hierarchy"),
            metadata=data.get("metadata", {}),
        )


@dataclass
class LLMViews:
    """
    LLM-generated auxiliary views for a chunk.
    
    Attributes:
        summary: Generated summary
        keywords: Extracted keywords
        topics: Identified topics
        predefined_questions: Generated questions
    """
    summary: str
    keywords: list[str]
    topics: list[str]
    predefined_questions: list[str]
    
    def to_dict(self) -> dict:
        """Convert to dictionary."""
        return {
            "summary": self.summary,
            "keywords": self.keywords,
            "topics": self.topics,
            "predefined_questions": self.predefined_questions,
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "LLMViews":
        """Create from dictionary."""
        return cls(
            summary=data.get("summary", ""),
            keywords=data.get("keywords", []),
            topics=data.get("topics", []),
            predefined_questions=data.get("predefined_questions", []),
        )
