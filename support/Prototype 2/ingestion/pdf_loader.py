"""
PDF loading and page rendering module.
"""

import fitz  # PyMuPDF
from pathlib import Path
from typing import Iterator, Optional
import hashlib
import numpy as np

from utils.logging import get_logger

logger = get_logger("PDFLoader")


class PDFLoader:
    """Loads PDF documents and renders pages as images."""
    
    def __init__(self, dpi: int = 150, max_pages: Optional[int] = None):
        self.dpi = dpi
        self.max_pages = max_pages
        self.zoom = dpi / 72.0
        logger.info(f"PDFLoader initialized with DPI={dpi}")
    
    def load(self, pdf_path: str) -> "PDFDocument":
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        
        doc = fitz.open(str(path))
        file_hash = self._compute_hash(path)
        logger.info(f"Loaded PDF: {path.name} ({doc.page_count} pages)")
        
        return PDFDocument(doc, path, file_hash, self.dpi, self.zoom, self.max_pages)
    
    def _compute_hash(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                hasher.update(chunk)
        return hasher.hexdigest()


class PDFDocument:
    """Represents a loaded PDF document."""
    
    def __init__(self, doc, path, file_hash, dpi, zoom, max_pages):
        self.doc = doc
        self.path = path
        self.file_hash = file_hash
        self.dpi = dpi
        self.zoom = zoom
        self.max_pages = max_pages
    
    @property
    def page_count(self) -> int:
        count = self.doc.page_count
        if self.max_pages:
            count = min(count, self.max_pages)
        return count
    
    @property
    def title(self) -> str:
        metadata = self.doc.metadata
        if metadata and metadata.get("title"):
            return metadata["title"]
        return self.path.stem
    
    def get_page_image(self, page_num: int) -> np.ndarray:
        if page_num >= self.page_count:
            raise IndexError(f"Page {page_num} out of range")
        
        page = self.doc[page_num]
        mat = fitz.Matrix(self.zoom, self.zoom)
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img = np.frombuffer(pix.samples, dtype=np.uint8)
        img = img.reshape(pix.height, pix.width, 3)
        return img
    
    def get_page_text(self, page_num: int) -> str:
        if page_num >= self.page_count:
            raise IndexError(f"Page {page_num} out of range")
        return self.doc[page_num].get_text()
    
    def iter_pages(self) -> Iterator[tuple[int, np.ndarray]]:
        for i in range(self.page_count):
            yield i, self.get_page_image(i)
    
    def is_scanned(self, page_num: int = 0) -> bool:
        text = self.get_page_text(page_num)
        return len(text.strip()) < 50
    
    def close(self) -> None:
        self.doc.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
