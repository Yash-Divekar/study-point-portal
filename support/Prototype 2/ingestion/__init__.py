"""
Ingestion Package - Document Processing Pipeline.

Provides unified document ingestion with:
- PDF loading and rendering
- Layout-aware block detection
- OCR text extraction
- Block type classification
"""

from .pdf_loader import PDFLoader, PDFDocument
from .layout import LayoutDetector, LayoutBlock
from .ocr import OCREngine
from .pipeline import IngestionPipeline, IngestionConfig, IngestionStats

__all__ = [
    "PDFLoader",
    "PDFDocument", 
    "LayoutDetector",
    "LayoutBlock",
    "OCREngine",
    "IngestionPipeline",
    "IngestionConfig",
    "IngestionStats",
]
