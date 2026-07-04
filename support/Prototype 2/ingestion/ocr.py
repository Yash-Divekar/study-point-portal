"""
OCR engine using PaddleOCR.
Extracts text from document images with confidence scores.
"""

import numpy as np
from typing import Optional

from utils.logging import get_logger

logger = get_logger("OCREngine")


class OCREngine:
    """OCR engine using PaddleOCR for text extraction."""
    
    def __init__(
        self,
        lang: str = "en",
        use_gpu: bool = False,
        det_db_thresh: float = 0.3,
        rec_batch_num: int = 6,
    ):
        self.lang = lang
        self.use_gpu = use_gpu
        self.det_db_thresh = det_db_thresh
        self.rec_batch_num = rec_batch_num
        self.ocr = None
        self._initialized = False
        logger.info(f"OCREngine configured (lang={lang}, gpu={use_gpu})")
    
    def _lazy_init(self) -> None:
        """Lazy initialization of PaddleOCR."""
        if self._initialized:
            return
        
        try:
            from paddleocr import PaddleOCR
            self.ocr = PaddleOCR(
                lang=self.lang,
                use_gpu=self.use_gpu,
                det_db_thresh=self.det_db_thresh,
                rec_batch_num=self.rec_batch_num,
                show_log=False,
            )
            self._initialized = True
            logger.info("PaddleOCR initialized successfully")
        except Exception as e:
            logger.warning(f"PaddleOCR not available: {e}. Text extraction will use fallback.")
            self.ocr = None
            self._initialized = True
    
    def is_available(self) -> bool:
        """Check if OCR is available."""
        self._lazy_init()
        return self.ocr is not None
    
    def extract_text(
        self,
        image: np.ndarray,
        bbox: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[str, float]:
        """
        Extract text from image or region.
        
        Args:
            image: Image as numpy array
            bbox: Optional bounding box (x0, y0, x1, y1) to crop
            
        Returns:
            Tuple of (extracted_text, average_confidence)
        """
        self._lazy_init()
        
        if self.ocr is None:
            return "", 0.0
        
        try:
            if bbox:
                x0, y0, x1, y1 = bbox
                x0, y0 = max(0, x0), max(0, y0)
                x1 = min(image.shape[1], x1)
                y1 = min(image.shape[0], y1)
                image = image[y0:y1, x0:x1]
            
            if image.size == 0:
                return "", 0.0
            
            result = self.ocr.ocr(image, cls=False)
            
            if not result or not result[0]:
                return "", 0.0
            
            texts = []
            confidences = []
            
            for line in result[0]:
                if len(line) >= 2:
                    text_info = line[1]
                    if isinstance(text_info, tuple) and len(text_info) >= 2:
                        texts.append(text_info[0])
                        confidences.append(text_info[1])
            
            if not texts:
                return "", 0.0
            
            full_text = " ".join(texts)
            avg_confidence = sum(confidences) / len(confidences)
            
            return full_text.strip(), avg_confidence
            
        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            return "", 0.0
    
    def extract_from_regions(
        self,
        image: np.ndarray,
        regions: list[tuple[int, int, int, int]],
    ) -> list[tuple[str, float]]:
        """
        Extract text from multiple regions.
        
        Args:
            image: Full page image
            regions: List of bounding boxes
            
        Returns:
            List of (text, confidence) tuples
        """
        results = []
        for bbox in regions:
            text, conf = self.extract_text(image, bbox)
            results.append((text, conf))
        return results
