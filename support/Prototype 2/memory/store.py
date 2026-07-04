"""
SQLite-based document store for persistent memory.
Handles storage and retrieval of documents, chunks, and hierarchy.
"""

import sqlite3
import json
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from .models import Document, Chunk, OCRBlock, HierarchyNode
from utils.logging import get_logger


logger = get_logger("DocumentStore")


class DocumentStore:
    """
    SQLite-based persistent storage for document memory.
    """
    
    def __init__(self, db_path: str):
        """
        Initialize the document store.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_database()
        logger.info(f"DocumentStore initialized at {self.db_path}")
    
    @contextmanager
    def _get_connection(self):
        """Context manager for database connections."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"Database error: {e}")
            raise
        finally:
            conn.close()
    
    def _init_database(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Documents table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    file_path TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    title TEXT,
                    total_pages INTEGER,
                    processed_at TEXT,
                    hierarchy_root TEXT,
                    metadata TEXT
                )
            """)
            
            # OCR Blocks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS ocr_blocks (
                    block_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    block_type TEXT NOT NULL,
                    text TEXT,
                    bbox TEXT,
                    ocr_confidence REAL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )
            """)
            
            # Chunks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    parent_id TEXT,
                    title TEXT,
                    text TEXT,
                    embedding TEXT,
                    page_range TEXT,
                    confidence REAL,
                    versions TEXT,
                    llm_views TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )
            """)
            
            # Hierarchy nodes table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS hierarchy_nodes (
                    node_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    parent_id TEXT,
                    level INTEGER,
                    title TEXT,
                    node_type TEXT,
                    block_ids TEXT,
                    chunk_ids TEXT,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
                )
            """)
            
            # Create indexes
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_blocks_doc ON ocr_blocks(doc_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_hierarchy_doc ON hierarchy_nodes(doc_id)")
            
            logger.debug("Database schema initialized")
    
    def save_document(self, document: Document) -> None:
        """
        Save a document and all its components.
        
        Args:
            document: Document object to save
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Insert document
            cursor.execute("""
                INSERT OR REPLACE INTO documents
                (doc_id, file_path, file_hash, title, total_pages, processed_at, hierarchy_root, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                document.doc_id,
                document.file_path,
                document.file_hash,
                document.title,
                document.total_pages,
                document.processed_at,
                document.hierarchy,
                json.dumps(document.metadata),
            ))
            
            # Insert blocks
            for block in document.blocks:
                cursor.execute("""
                    INSERT OR REPLACE INTO ocr_blocks
                    (block_id, doc_id, page, block_type, text, bbox, ocr_confidence)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    block.block_id,
                    document.doc_id,
                    block.page,
                    block.block_type,
                    block.text,
                    json.dumps(block.bbox),
                    block.ocr_confidence,
                ))
            
            # Insert chunks
            for chunk in document.chunks:
                cursor.execute("""
                    INSERT OR REPLACE INTO chunks
                    (chunk_id, doc_id, parent_id, title, text, embedding, page_range, confidence, versions, llm_views)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    chunk.chunk_id,
                    document.doc_id,
                    chunk.parent_id,
                    chunk.title,
                    chunk.text,
                    json.dumps(chunk.embedding),
                    json.dumps(chunk.page_range),
                    chunk.confidence,
                    json.dumps(chunk.versions),
                    json.dumps(chunk.llm_views) if chunk.llm_views else None,
                ))
            
            logger.info(f"Saved document {document.doc_id} with {len(document.blocks)} blocks and {len(document.chunks)} chunks")
    
    def get_document(self, doc_id: str) -> Optional[Document]:
        """
        Retrieve a document by ID.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document object or None if not found
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Get document
            cursor.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
            row = cursor.fetchone()
            
            if not row:
                return None
            
            # Get blocks
            cursor.execute("SELECT * FROM ocr_blocks WHERE doc_id = ?", (doc_id,))
            blocks = [
                OCRBlock(
                    block_id=r["block_id"],
                    page=r["page"],
                    block_type=r["block_type"],
                    text=r["text"],
                    bbox=tuple(json.loads(r["bbox"])),
                    ocr_confidence=r["ocr_confidence"],
                )
                for r in cursor.fetchall()
            ]
            
            # Get chunks
            cursor.execute("SELECT * FROM chunks WHERE doc_id = ?", (doc_id,))
            chunks = [
                Chunk(
                    chunk_id=r["chunk_id"],
                    parent_id=r["parent_id"],
                    title=r["title"],
                    text=r["text"],
                    embedding=json.loads(r["embedding"]) if r["embedding"] else [],
                    page_range=tuple(json.loads(r["page_range"])),
                    confidence=r["confidence"],
                    versions=json.loads(r["versions"]) if r["versions"] else [],
                    llm_views=json.loads(r["llm_views"]) if r["llm_views"] else None,
                )
                for r in cursor.fetchall()
            ]
            
            return Document(
                doc_id=row["doc_id"],
                file_path=row["file_path"],
                file_hash=row["file_hash"],
                title=row["title"],
                total_pages=row["total_pages"],
                processed_at=row["processed_at"],
                blocks=blocks,
                chunks=chunks,
                hierarchy=row["hierarchy_root"],
                metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            )
    
    def save_hierarchy_node(self, doc_id: str, node: HierarchyNode) -> None:
        """
        Save a hierarchy node.
        
        Args:
            doc_id: Document identifier
            node: HierarchyNode to save
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT OR REPLACE INTO hierarchy_nodes
                (node_id, doc_id, parent_id, level, title, node_type, block_ids, chunk_ids)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                node.node_id,
                doc_id,
                node.parent_id,
                node.level,
                node.title,
                node.node_type,
                json.dumps(node.block_ids),
                json.dumps(node.chunk_ids),
            ))
    
    def get_hierarchy_nodes(self, doc_id: str) -> list[HierarchyNode]:
        """
        Get all hierarchy nodes for a document.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            List of HierarchyNode objects
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM hierarchy_nodes WHERE doc_id = ?", (doc_id,))
            
            return [
                HierarchyNode(
                    node_id=r["node_id"],
                    parent_id=r["parent_id"],
                    level=r["level"],
                    title=r["title"],
                    node_type=r["node_type"],
                    block_ids=json.loads(r["block_ids"]) if r["block_ids"] else [],
                    chunk_ids=json.loads(r["chunk_ids"]) if r["chunk_ids"] else [],
                )
                for r in cursor.fetchall()
            ]
    
    def update_chunk(self, doc_id: str, chunk: Chunk) -> None:
        """
        Update an existing chunk.
        
        Args:
            doc_id: Document identifier
            chunk: Updated Chunk object
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE chunks SET
                    parent_id = ?,
                    title = ?,
                    text = ?,
                    embedding = ?,
                    page_range = ?,
                    confidence = ?,
                    versions = ?,
                    llm_views = ?
                WHERE chunk_id = ? AND doc_id = ?
            """, (
                chunk.parent_id,
                chunk.title,
                chunk.text,
                json.dumps(chunk.embedding),
                json.dumps(chunk.page_range),
                chunk.confidence,
                json.dumps(chunk.versions),
                json.dumps(chunk.llm_views) if chunk.llm_views else None,
                chunk.chunk_id,
                doc_id,
            ))
            logger.debug(f"Updated chunk {chunk.chunk_id}")
    
    def get_all_documents(self) -> list[Document]:
        """
        Get all documents (without full block/chunk data).
        
        Returns:
            List of Document objects with basic info
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM documents")
            
            return [
                Document(
                    doc_id=r["doc_id"],
                    file_path=r["file_path"],
                    file_hash=r["file_hash"],
                    title=r["title"],
                    total_pages=r["total_pages"],
                    processed_at=r["processed_at"],
                    hierarchy=r["hierarchy_root"],
                    metadata=json.loads(r["metadata"]) if r["metadata"] else {},
                )
                for r in cursor.fetchall()
            ]
    
    def document_exists(self, file_hash: str) -> bool:
        """
        Check if a document with given hash already exists.
        
        Args:
            file_hash: Hash of file contents
            
        Returns:
            True if document exists
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM documents WHERE file_hash = ?", (file_hash,))
            return cursor.fetchone() is not None
