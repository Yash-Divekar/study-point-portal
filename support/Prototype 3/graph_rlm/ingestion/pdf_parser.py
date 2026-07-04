"""
PDF Parser for Graph-RLM.

This module handles PDF text extraction with page-level metadata.
Single Responsibility: Extract text content from PDF files.
"""

from pathlib import Path
from dataclasses import dataclass
from typing import Iterator

from pypdf import PdfReader
from rich.console import Console

console = Console()


@dataclass
class PageContent:
    """
    Represents extracted content from a single PDF page.
    
    Attributes:
        page_number: 1-indexed page number.
        text: Extracted text content.
        char_count: Number of characters on the page.
    """
    page_number: int
    text: str
    char_count: int


@dataclass
class DocumentContent:
    """
    Represents the full extracted content from a PDF document.
    
    Attributes:
        source_path: Original file path.
        pages: List of page contents.
        total_pages: Number of pages in the document.
        total_chars: Total character count.
    """
    source_path: str
    pages: list[PageContent]
    total_pages: int
    total_chars: int
    
    @property
    def full_text(self) -> str:
        """Get the full document text as a single string."""
        return "\n\n".join(page.text for page in self.pages)


class PDFParser:
    """
    PDF text extractor using pypdf.
    
    Extracts text content from PDF files, preserving page boundaries
    and metadata for downstream processing.
    
    Example:
        parser = PDFParser()
        doc = parser.parse("document.pdf")
        print(doc.full_text)
    """
    
    def __init__(self) -> None:
        """Initialize the PDF parser."""
        pass
    
    def parse(self, file_path: str | Path) -> DocumentContent:
        """
        Parse a PDF file and extract text content.
        
        Args:
            file_path: Path to the PDF file.
            
        Returns:
            DocumentContent with extracted text and metadata.
            
        Raises:
            FileNotFoundError: If the file doesn't exist.
            ValueError: If the file is not a valid PDF.
        """
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")
        
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"File is not a PDF: {path}")
        
        console.print(f"[blue]📄 Parsing PDF:[/blue] {path.name}")
        
        pages = list(self._extract_pages(path))
        total_chars = sum(p.char_count for p in pages)
        
        console.print(
            f"[green]✓[/green] Extracted {len(pages)} pages, "
            f"{total_chars:,} characters"
        )
        
        return DocumentContent(
            source_path=str(path),
            pages=pages,
            total_pages=len(pages),
            total_chars=total_chars,
        )
    
    def _extract_pages(self, path: Path) -> Iterator[PageContent]:
        """
        Extract text from each page of a PDF.
        
        Args:
            path: Path to the PDF file.
            
        Yields:
            PageContent for each page.
        """
        reader = PdfReader(path)
        
        for i, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = self._clean_page_text(text)
            
            yield PageContent(
                page_number=i,
                text=text,
                char_count=len(text),
            )
    
    def _clean_page_text(self, text: str) -> str:
        """
        Clean extracted page text.
        
        Removes excessive whitespace while preserving paragraph structure.
        
        Args:
            text: Raw extracted text.
            
        Returns:
            Cleaned text.
        """
        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        
        # Remove excessive blank lines (keep max 2 consecutive)
        import re
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
