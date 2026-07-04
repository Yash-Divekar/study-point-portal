"""
Text Chunker for Graph-RLM.

This module handles text segmentation into chunks for vectorization.
Single Responsibility: Split text into semantically meaningful chunks.
"""

from dataclasses import dataclass, field
from typing import Callable

from graph_rlm.config.settings import settings
from graph_rlm.utils.helpers import generate_uuid


@dataclass
class Chunk:
    """
    Represents a single text chunk.
    
    Attributes:
        id: Unique identifier for the chunk.
        text: The chunk text content.
        index: Position in the document (0-indexed).
        start_char: Starting character position in source.
        end_char: Ending character position in source.
        metadata: Additional metadata (page number, etc.).
    """
    id: str
    text: str
    index: int
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)
    
    @property
    def char_count(self) -> int:
        """Number of characters in the chunk."""
        return len(self.text)


class TextChunker:
    """
    Text chunking with configurable strategies.
    
    Supports simple character-based chunking (Phase 1) with hooks
    for semantic chunking (Phase 2).
    
    Example:
        chunker = TextChunker(chunk_size=500, overlap=50)
        chunks = chunker.chunk(document_text)
    """
    
    def __init__(
        self,
        chunk_size: int | None = None,
        overlap: int | None = None,
        separator: str = "\n\n",
    ) -> None:
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Target size for each chunk in characters.
            overlap: Number of overlapping characters between chunks.
            separator: Preferred split point (paragraphs by default).
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.overlap = overlap or settings.chunk_overlap
        self.separator = separator
    
    def chunk(
        self,
        text: str,
        source_id: str = "",
        metadata: dict | None = None,
    ) -> list[Chunk]:
        """
        Split text into chunks.
        
        Args:
            text: The text to chunk.
            source_id: Identifier for the source document.
            metadata: Additional metadata to attach to chunks.
            
        Returns:
            List of Chunk objects.
        """
        if not text.strip():
            return []
        
        base_metadata = metadata or {}
        base_metadata["source_id"] = source_id
        
        chunks = self._split_with_separator(text)
        
        return [
            Chunk(
                id=generate_uuid(),
                text=chunk_text,
                index=i,
                start_char=start,
                end_char=end,
                metadata={**base_metadata, "chunk_index": i},
            )
            for i, (chunk_text, start, end) in enumerate(chunks)
        ]
    
    def _split_with_separator(
        self, text: str
    ) -> list[tuple[str, int, int]]:
        """
        Split text preferring separator boundaries.
        
        First splits by separator (paragraphs), then merges small
        segments or splits large ones to meet chunk_size target.
        
        Args:
            text: Text to split.
            
        Returns:
            List of (chunk_text, start_char, end_char) tuples.
        """
        # Split into paragraphs first
        paragraphs = text.split(self.separator)
        
        chunks: list[tuple[str, int, int]] = []
        current_chunk = ""
        current_start = 0
        char_position = 0
        
        for para in paragraphs:
            para_with_sep = para + self.separator
            para_len = len(para_with_sep)
            
            # If adding this paragraph exceeds chunk_size
            if len(current_chunk) + para_len > self.chunk_size:
                # Save current chunk if not empty
                if current_chunk.strip():
                    chunks.append((
                        current_chunk.strip(),
                        current_start,
                        char_position,
                    ))
                
                # Handle paragraphs larger than chunk_size
                if para_len > self.chunk_size:
                    sub_chunks = self._force_split(
                        para,
                        char_position,
                    )
                    chunks.extend(sub_chunks)
                    current_chunk = ""
                    current_start = char_position + para_len
                else:
                    # Start new chunk with overlap
                    overlap_text = self._get_overlap(current_chunk)
                    current_chunk = overlap_text + para_with_sep
                    current_start = char_position - len(overlap_text)
            else:
                current_chunk += para_with_sep
            
            char_position += para_len
        
        # Don't forget the last chunk
        if current_chunk.strip():
            chunks.append((
                current_chunk.strip(),
                current_start,
                char_position,
            ))
        
        return chunks
    
    def _force_split(
        self, text: str, start_pos: int
    ) -> list[tuple[str, int, int]]:
        """
        Force-split text that exceeds chunk_size.
        
        Args:
            text: Text to split.
            start_pos: Starting position in source document.
            
        Returns:
            List of (chunk_text, start_char, end_char) tuples.
        """
        chunks = []
        pos = 0
        
        while pos < len(text):
            end = min(pos + self.chunk_size, len(text))
            chunk_text = text[pos:end]
            
            chunks.append((
                chunk_text.strip(),
                start_pos + pos,
                start_pos + end,
            ))
            
            pos = end - self.overlap
            if self.overlap >= self.chunk_size:
                pos = end
        
        return chunks
    
    def _get_overlap(self, text: str) -> str:
        """
        Get the overlap portion from the end of text.
        
        Args:
            text: Text to extract overlap from.
            
        Returns:
            Overlap text.
        """
        if len(text) <= self.overlap:
            return text
        return text[-self.overlap:]
