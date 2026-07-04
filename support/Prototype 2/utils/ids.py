"""
ID generation utilities for deterministic and unique identifiers.
Ensures reproducible IDs for documents, chunks, and blocks.
"""

import hashlib
import uuid
from typing import Optional


def generate_id(prefix: str = "", seed: Optional[str] = None) -> str:
    """
    Generate a unique ID with optional prefix and deterministic seed.
    
    Args:
        prefix: Optional prefix for the ID
        seed: Optional seed for deterministic ID generation
        
    Returns:
        Unique identifier string
    """
    if seed is not None:
        # Deterministic ID based on seed
        hash_obj = hashlib.sha256(seed.encode("utf-8"))
        id_part = hash_obj.hexdigest()[:16]
    else:
        # Random UUID-based ID
        id_part = uuid.uuid4().hex[:16]
    
    if prefix:
        return f"{prefix}_{id_part}"
    return id_part


def generate_block_id(
    doc_id: str,
    page: int,
    block_index: int,
    block_type: str,
) -> str:
    """
    Generate a deterministic block ID.
    
    Args:
        doc_id: Document identifier
        page: Page number
        block_index: Block index within the page
        block_type: Type of block (title, text, etc.)
        
    Returns:
        Deterministic block identifier
    """
    seed = f"{doc_id}:page{page}:idx{block_index}:{block_type}"
    return generate_id(prefix="blk", seed=seed)


def generate_chunk_id(
    doc_id: str,
    parent_id: Optional[str],
    text_hash: str,
    sequence: int,
) -> str:
    """
    Generate a deterministic chunk ID.
    
    Args:
        doc_id: Document identifier
        parent_id: Parent chunk/section ID
        text_hash: Hash of chunk text content
        sequence: Sequence number within parent
        
    Returns:
        Deterministic chunk identifier
    """
    parent_part = parent_id or "root"
    seed = f"{doc_id}:{parent_part}:{text_hash[:8]}:{sequence}"
    return generate_id(prefix="chk", seed=seed)


def generate_document_id(file_path: str, file_hash: str) -> str:
    """
    Generate a deterministic document ID.
    
    Args:
        file_path: Path to the document file
        file_hash: Hash of file contents
        
    Returns:
        Deterministic document identifier
    """
    seed = f"{file_path}:{file_hash}"
    return generate_id(prefix="doc", seed=seed)


def hash_text(text: str) -> str:
    """
    Generate a hash of text content.
    
    Args:
        text: Text to hash
        
    Returns:
        SHA256 hash of the text
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
