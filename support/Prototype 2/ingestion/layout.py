"""
Layout detection module using LayoutParser.
Detects document structure: titles, text, lists, tables, figures.
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional

from utils.logging import get_logger

logger = get_logger("LayoutDetector")


@dataclass
class LayoutBlock:
    """Detected layout block."""
    block_type: str
    bbox: tuple[int, int, int, int]
    confidence: float
    text: str = ""


class LayoutDetector:
    """Detects document layout using LayoutParser with PubLayNet model."""
    
    BLOCK_TYPES = {
        0: "text",
        1: "title",
        2: "list",
        3: "table",
        4: "figure",
    }
    
    def __init__(self, confidence_threshold: float = 0.5, device: str = "cpu"):
        self.confidence_threshold = confidence_threshold
        self.device = device
        self.model = None
        self._initialized = False
        logger.info(f"LayoutDetector configured (threshold={confidence_threshold})")
    
    def _lazy_init(self) -> None:
        """Lazy initialization of the layout model."""
        if self._initialized:
            return
        
        try:
            import layoutparser as lp
            self.model = lp.Detectron2LayoutModel(
                config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
                extra_config=["MODEL.DEVICE", self.device],
                label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            )
            self._initialized = True
            logger.info("LayoutParser model loaded successfully")
        except Exception as e:
            logger.warning(f"LayoutParser not available: {e}. Using fallback detection.")
            self._initialized = True
    
    def detect(self, image: np.ndarray) -> list[LayoutBlock]:
        """
        Detect layout blocks in an image.
        
        Args:
            image: Page image as numpy array (H, W, 3)
            
        Returns:
            List of detected LayoutBlock objects
        """
        self._lazy_init()
        
        if self.model is None:
            return self._fallback_detect(image)
        
        try:
            layout = self.model.detect(image)
            blocks = []
            
            for block in layout:
                if block.score >= self.confidence_threshold:
                    block_type = block.type.lower() if hasattr(block, 'type') else "text"
                    bbox = (
                        int(block.block.x_1),
                        int(block.block.y_1),
                        int(block.block.x_2),
                        int(block.block.y_2),
                    )
                    blocks.append(LayoutBlock(
                        block_type=block_type,
                        bbox=bbox,
                        confidence=float(block.score),
                    ))
            
            blocks.sort(key=lambda b: (b.bbox[1], b.bbox[0]))
            logger.debug(f"Detected {len(blocks)} layout blocks")
            return blocks
            
        except Exception as e:
            logger.error(f"Layout detection failed: {e}")
            return self._fallback_detect(image)
    
    def _fallback_detect(self, image: np.ndarray) -> list[LayoutBlock]:
        """Fallback: treat entire page as single text block."""
        h, w = image.shape[:2]
        margin = 50
        return [LayoutBlock(
            block_type="text",
            bbox=(margin, margin, w - margin, h - margin),
            confidence=0.5,
        )]
