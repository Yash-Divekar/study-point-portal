"""
Ingestion Pipeline - Unified Document Processing Orchestrator.

Combines PDF loading, layout detection, and OCR extraction into a single
coherent pipeline with proper error handling and progress tracking.

References:
    - DocParser (Zhang et al., 2023): Unified document parsing
    - LayoutLM (Xu et al., 2020): Layout-aware document understanding
"""

from dataclasses import dataclass, field
from typing import Optional, Iterator, Callable
from pathlib import Path
import time

from .pdf_loader import PDFLoader, PDFDocument
from .layout import LayoutDetector, LayoutBlock
from .ocr import OCREngine
from memory.models import OCRBlock, Document
from intelligence.document_stats import DocumentStats
from intelligence.block_classifier import BlockClassifier
from utils.logging import get_logger
from utils.ids import generate_block_id, generate_document_id

logger = get_logger("IngestionPipeline")


@dataclass
class IngestionConfig:
    """Configuration for ingestion pipeline."""
    dpi: int = 150
    max_pages: Optional[int] = None
    layout_confidence: float = 0.5
    ocr_language: str = "en"
    ocr_min_confidence: float = 0.7
    use_gpu: bool = False
    enable_block_classification: bool = True


@dataclass
class IngestionStats:
    """Statistics from ingestion process."""
    total_pages: int = 0
    processed_pages: int = 0
    total_blocks: int = 0
    blocks_by_type: dict = field(default_factory=dict)
    avg_ocr_confidence: float = 0.0
    processing_time_seconds: float = 0.0
    is_scanned: bool = False
    
    def to_dict(self) -> dict:
        return {
            "total_pages": self.total_pages,
            "processed_pages": self.processed_pages,
            "total_blocks": self.total_blocks,
            "blocks_by_type": self.blocks_by_type,
            "avg_ocr_confidence": round(self.avg_ocr_confidence, 3),
            "processing_time_seconds": round(self.processing_time_seconds, 2),
            "is_scanned": self.is_scanned,
        }


@dataclass
class PageResult:
    """Result from processing a single page."""
    page_num: int
    blocks: list[OCRBlock]
    layout_blocks: list[LayoutBlock]
    processing_time: float


class IngestionPipeline:
    """
    Unified document ingestion pipeline.
    
    Pipeline stages:
    1. PDF Loading: Render pages as images
    2. Layout Detection: Identify block regions and types
    3. OCR Extraction: Extract text from each region
    4. Block Classification: Refine block types using ML
    5. Statistics Computation: Compute document-level stats
    
    Mathematical Foundation:
    - OCR Confidence: P(correct | image) from character-level posteriors
    - Layout Confidence: P(type | features) from detection model
    - Combined Confidence: min(ocr_conf, layout_conf) as conservative estimate
    """
    
    def __init__(self, config: Optional[IngestionConfig] = None):
        self.config = config or IngestionConfig()
        
        # Initialize components (lazy loading)
        self.pdf_loader = PDFLoader(
            dpi=self.config.dpi,
            max_pages=self.config.max_pages,
        )
        self.layout_detector = LayoutDetector(
            confidence_threshold=self.config.layout_confidence,
            device="cpu",
        )
        self.ocr_engine = OCREngine(
            lang=self.config.ocr_language,
            use_gpu=self.config.use_gpu,
        )
        self.block_classifier = BlockClassifier()
        self.doc_stats = DocumentStats()
        
        logger.info(f"IngestionPipeline initialized with config: {self.config}")
    
    def process(
        self,
        pdf_path: str,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> tuple[Document, IngestionStats]:
        """
        Process a PDF document through the full pipeline.
        
        Args:
            pdf_path: Path to PDF file
            progress_callback: Optional callback(current_page, total_pages)
            
        Returns:
            Tuple of (Document, IngestionStats)
        """
        start_time = time.time()
        stats = IngestionStats()
        
        logger.info(f"Starting ingestion: {pdf_path}")
        
        # Load PDF
        pdf_doc = self.pdf_loader.load(pdf_path)
        stats.total_pages = pdf_doc.page_count
        stats.is_scanned = pdf_doc.is_scanned()
        
        # Generate document ID
        doc_id = generate_document_id(pdf_path, pdf_doc.file_hash)
        
        all_blocks: list[OCRBlock] = []
        confidence_sum = 0.0
        
        # Process each page
        with pdf_doc:
            for page_num, page_image in pdf_doc.iter_pages():
                page_start = time.time()
                
                # Stage 1: Layout detection
                layout_blocks = self.layout_detector.detect(page_image)
                
                # Stage 2: OCR extraction for each block (or fallback)
                if layout_blocks and self.ocr_engine.is_available():
                    page_blocks = self._process_page_blocks(
                        doc_id=doc_id,
                        page_num=page_num,
                        page_image=page_image,
                        layout_blocks=layout_blocks,
                    )
                else:
                    # Fallback: Use native PDF text extraction
                    page_blocks = self._extract_native_text(
                        doc_id=doc_id,
                        page_num=page_num,
                        pdf_doc=pdf_doc,
                    )
                
                # Accumulate blocks
                for block in page_blocks:
                    all_blocks.append(block)
                    confidence_sum += block.ocr_confidence
                    
                    # Count by type
                    if block.block_type not in stats.blocks_by_type:
                        stats.blocks_by_type[block.block_type] = 0
                    stats.blocks_by_type[block.block_type] += 1
                
                stats.processed_pages += 1
                
                if progress_callback:
                    progress_callback(page_num + 1, stats.total_pages)
                
                page_time = time.time() - page_start
                logger.debug(f"Page {page_num + 1}/{stats.total_pages}: "
                           f"{len(page_blocks)} blocks in {page_time:.2f}s")
        
        # Finalize statistics
        stats.total_blocks = len(all_blocks)
        if all_blocks:
            stats.avg_ocr_confidence = confidence_sum / len(all_blocks)
        stats.processing_time_seconds = time.time() - start_time
        
        # Compute document-level statistics for adaptive thresholds
        self._compute_document_stats(all_blocks)
        
        # Optionally refine block types using classifier
        if self.config.enable_block_classification:
            all_blocks = self._refine_block_types(all_blocks)
        
        # Create document
        from datetime import datetime
        document = Document(
            doc_id=doc_id,
            file_path=pdf_path,
            file_hash=pdf_doc.file_hash,
            title=pdf_doc.title,
            total_pages=stats.total_pages,
            processed_at=datetime.now().isoformat(),
            blocks=all_blocks,
            metadata={
                "is_scanned": stats.is_scanned,
                "dpi": self.config.dpi,
            },
        )
        
        logger.info(f"Ingestion complete: {stats.total_blocks} blocks, "
                   f"avg_conf={stats.avg_ocr_confidence:.3f}, "
                   f"time={stats.processing_time_seconds:.2f}s")
        
        return document, stats
    
    def _process_page_blocks(
        self,
        doc_id: str,
        page_num: int,
        page_image,
        layout_blocks: list[LayoutBlock],
    ) -> list[OCRBlock]:
        """Process layout blocks into OCR blocks."""
        ocr_blocks = []
        
        for block_idx, layout_block in enumerate(layout_blocks):
            # Extract text via OCR
            text, ocr_conf = self.ocr_engine.extract_text(
                page_image,
                bbox=layout_block.bbox,
            )
            
            # Skip empty or low-confidence blocks
            if not text.strip():
                continue
            if ocr_conf < self.config.ocr_min_confidence:
                logger.debug(f"Skipping low-confidence block: conf={ocr_conf:.2f}")
                continue
            
            # Create OCR block
            block_id = generate_block_id(
                doc_id=doc_id,
                page=page_num,
                block_index=block_idx,
                block_type=layout_block.block_type,
            )
            
            # Combined confidence: conservative estimate
            combined_conf = min(ocr_conf, layout_block.confidence)
            
            ocr_block = OCRBlock(
                block_id=block_id,
                page=page_num + 1,  # 1-indexed for display
                block_type=layout_block.block_type,
                text=text.strip(),
                bbox=layout_block.bbox,
                ocr_confidence=combined_conf,
            )
            ocr_blocks.append(ocr_block)
        
        return ocr_blocks
    
    def _extract_native_text(
        self,
        doc_id: str,
        page_num: int,
        pdf_doc,
    ) -> list[OCRBlock]:
        """
        Extract text directly from PDF using PyMuPDF with font analysis.
        
        Fallback for native PDFs when OCR is not available.
        """
        import re
        
        page = pdf_doc.doc[page_num]
        
        # Get detailed block info with font sizes
        try:
            dict_blocks = page.get_text("dict")["blocks"]
        except Exception:
            # Fallback to simple text extraction
            return self._simple_text_extraction(doc_id, page_num, pdf_doc)
        
        # Collect font sizes for statistics
        all_font_sizes = []
        block_data = []
        
        for block in dict_blocks:
            if "lines" not in block:
                continue
            
            # Extract text and font info from block
            block_text = ""
            block_fonts = []
            
            for line in block["lines"]:
                for span in line["spans"]:
                    block_text += span["text"]
                    if "size" in span:
                        block_fonts.append(span["size"])
                block_text += " "
            
            block_text = block_text.strip()
            if len(block_text) < 5:
                continue
            
            avg_font = sum(block_fonts) / len(block_fonts) if block_fonts else 12.0
            all_font_sizes.extend(block_fonts)
            block_data.append((block_text, avg_font, block.get("bbox", (0, 0, 0, 0))))
        
        if not block_data:
            return self._simple_text_extraction(doc_id, page_num, pdf_doc)
        
        # Compute font statistics for title detection
        median_font = sorted(all_font_sizes)[len(all_font_sizes) // 2] if all_font_sizes else 12.0
        font_threshold = median_font * 1.15  # 15% larger than median
        
        blocks = []
        for idx, (text, font_size, bbox) in enumerate(block_data):
            # Detect title using multiple signals
            is_title = self._detect_title(text, font_size, font_threshold)
            block_type = "title" if is_title else "text"
            
            block_id = generate_block_id(
                doc_id=doc_id,
                page=page_num,
                block_index=idx,
                block_type=block_type,
            )
            
            blocks.append(OCRBlock(
                block_id=block_id,
                page=page_num + 1,
                block_type=block_type,
                text=text,
                bbox=tuple(int(x) for x in bbox),
                ocr_confidence=0.95,
            ))
        
        return blocks
    
    def _detect_title(self, text: str, font_size: float, font_threshold: float) -> bool:
        """Detect if text is a title using multiple signals."""
        import re
        
        score = 0.0
        
        # Font size signal (larger than median)
        if font_size >= font_threshold:
            score += 0.35
        
        # Length signal (titles are short)
        if len(text) < 80:
            score += 0.2
        elif len(text) < 120:
            score += 0.1
        
        # Pattern signals
        if re.match(r'^[IVX0-9]+\.?\s+\w', text):  # Numbered sections
            score += 0.3
        if text.isupper() and len(text) < 60:  # ALL CAPS
            score += 0.3
        if text.endswith(':'):  # Ends with colon
            score += 0.15
        if re.match(r'^(Abstract|Introduction|Conclusion|References|Appendix|Chapter|Section)\b', text, re.I):
            score += 0.4
        
        # No period at end (titles don't end with periods)
        if not text.rstrip().endswith('.') and len(text) < 100:
            score += 0.1
        
        return score >= 0.45
    
    def _simple_text_extraction(self, doc_id: str, page_num: int, pdf_doc) -> list[OCRBlock]:
        """Simple fallback text extraction."""
        import re
        
        text = pdf_doc.get_page_text(page_num)
        if not text.strip():
            return []
        
        paragraphs = re.split(r'\n\s*\n', text)
        blocks = []
        
        for idx, para in enumerate(paragraphs):
            para = para.strip()
            if len(para) < 10:
                continue
            
            is_title = (
                len(para) < 100 and 
                (para.isupper() or 
                 re.match(r'^[IVX0-9]+\.?\s', para) or
                 re.match(r'^[A-Z][^.!?]*$', para))
            )
            block_type = "title" if is_title else "text"
            
            blocks.append(OCRBlock(
                block_id=generate_block_id(doc_id, page_num, idx, block_type),
                page=page_num + 1,
                block_type=block_type,
                text=para,
                ocr_confidence=0.95,
            ))
        
        return blocks
    
    def _compute_document_stats(self, blocks: list[OCRBlock]) -> None:
        """Compute document-level statistics for adaptive thresholds."""
        # Create dummy block objects with required attributes
        @dataclass
        class StatBlock:
            text: str
            avg_font_size: float = 12.0
        
        stat_blocks = [StatBlock(text=b.text) for b in blocks]
        self.doc_stats.compute(stat_blocks)
        self.block_classifier.set_document_stats(self.doc_stats)
    
    def _refine_block_types(self, blocks: list[OCRBlock]) -> list[OCRBlock]:
        """Refine block types using ML-based classifier."""
        refined = []
        
        for i, block in enumerate(blocks):
            # Get context
            prev_type = blocks[i - 1].block_type if i > 0 else None
            next_type = blocks[i + 1].block_type if i < len(blocks) - 1 else None
            
            # Classify using features
            refined_type = self.block_classifier.classify_block(
                text=block.text,
                next_block_type=next_type,
                prev_block_type=prev_type,
            )
            
            # Update block type if classification is confident
            refined_block = OCRBlock(
                block_id=block.block_id,
                page=block.page,
                block_type=refined_type,  # Use refined type
                text=block.text,
                bbox=block.bbox,
                ocr_confidence=block.ocr_confidence,
            )
            refined.append(refined_block)
        
        # Log refinement stats
        type_changes = sum(1 for o, r in zip(blocks, refined) 
                         if o.block_type != r.block_type)
        if type_changes > 0:
            logger.info(f"Block classification refined {type_changes} block types")
        
        return refined
    
    def iter_pages(
        self,
        pdf_path: str,
    ) -> Iterator[PageResult]:
        """
        Iterator interface for page-by-page processing.
        
        Yields:
            PageResult for each processed page
        """
        pdf_doc = self.pdf_loader.load(pdf_path)
        doc_id = generate_document_id(pdf_path, pdf_doc.file_hash)
        
        with pdf_doc:
            for page_num, page_image in pdf_doc.iter_pages():
                start_time = time.time()
                
                layout_blocks = self.layout_detector.detect(page_image)
                ocr_blocks = self._process_page_blocks(
                    doc_id=doc_id,
                    page_num=page_num,
                    page_image=page_image,
                    layout_blocks=layout_blocks,
                )
                
                yield PageResult(
                    page_num=page_num,
                    blocks=ocr_blocks,
                    layout_blocks=layout_blocks,
                    processing_time=time.time() - start_time,
                )
