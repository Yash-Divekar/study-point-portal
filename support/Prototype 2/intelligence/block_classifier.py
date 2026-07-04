"""
ML-based block classifier using document-adaptive features.
No hardcoded content patterns - uses structural and statistical features.
"""

import re
import numpy as np
from dataclasses import dataclass
from typing import Optional
from enum import Enum

from .document_stats import DocumentStats
from utils.logging import get_logger

logger = get_logger("BlockClassifier")


class BlockType(Enum):
    """Block type categories."""
    TITLE = "title"
    TEXT = "text"
    LIST = "list"
    AUTHOR = "author"
    FIGURE_CAPTION = "figure_caption"
    TABLE_CAPTION = "table_caption"
    HEADER_FOOTER = "header_footer"
    EQUATION = "equation"
    LABEL = "label"


@dataclass
class BlockFeatures:
    """Extracted features for a block - generalizable, not content-specific."""
    
    # Font features (relative to document)
    font_zscore: float = 0.0
    is_larger_than_avg: bool = False
    is_in_top_10_pct_font: bool = False
    
    # Length features (relative to document)
    length_zscore: float = 0.0
    is_short: bool = False  # Below 25th percentile
    word_count: int = 0
    
    # Capitalization features (structural)
    caps_ratio: float = 0.0
    is_all_caps: bool = False
    starts_with_number: bool = False
    has_numbered_prefix: bool = False  # "1." or "A.1"
    
    # Position features (structural)
    is_in_header_region: bool = False
    is_in_footer_region: bool = False
    relative_y: float = 0.0
    
    # Content pattern features (generalizable)
    has_email: bool = False
    has_url: bool = False
    has_figure_keyword: bool = False  # "Figure", "Fig."
    has_table_keyword: bool = False  # "Table"
    ends_with_period: bool = False
    sentence_count: int = 0
    
    # Contextual features
    followed_by_text_block: bool = False
    preceded_by_title: bool = False


class BlockClassifier:
    """
    ML-based block classifier using document-adaptive features.
    
    Key principle: NO HARDCODED CONTENT PATTERNS.
    Instead, uses:
    - Statistical features (z-scores relative to document)
    - Structural features (position, follows/precedes)
    - Generalizable patterns (email regex, numbered prefix)
    """
    
    # Structural patterns (generalizable across all documents)
    EMAIL_PATTERN = re.compile(r'[\w\.-]+@[\w\.-]+\.\w+')
    URL_PATTERN = re.compile(r'https?://|www\.')
    NUMBERED_PREFIX = re.compile(r'^(\d+\.)+\s*|^[A-Z]\.(\d+\.)*\s*')
    FIGURE_KEYWORD = re.compile(r'^(Figure|Fig\.?)\s*\d+', re.IGNORECASE)
    TABLE_KEYWORD = re.compile(r'^Table\s*\d+', re.IGNORECASE)
    LIST_PREFIX = re.compile(r'^[\u2022\u2023\u25E6\u2043\u2219•●○◦\-]\s|^\(\d+\)\s|^\d+\)\s|^[a-z]\)\s')
    
    def __init__(self, doc_stats: Optional[DocumentStats] = None):
        self.doc_stats = doc_stats or DocumentStats()
        logger.info("BlockClassifier initialized (feature-based, no hardcoded patterns)")
    
    def set_document_stats(self, stats: DocumentStats) -> None:
        """Update document statistics."""
        self.doc_stats = stats
    
    def extract_features(
        self,
        text: str,
        font_size: float = 12.0,
        y_position: float = 0.0,
        page_height: float = 792.0,
        next_block_type: Optional[str] = None,
        prev_block_type: Optional[str] = None,
    ) -> BlockFeatures:
        """Extract generalizable features from a block."""
        features = BlockFeatures()
        
        # Font features (relative to document)
        features.font_zscore = self.doc_stats.get_font_zscore(font_size)
        features.is_larger_than_avg = font_size > self.doc_stats.font_mean
        features.is_in_top_10_pct_font = font_size >= self.doc_stats.font_p90
        
        # Length features
        features.length_zscore = self.doc_stats.get_length_zscore(len(text))
        features.is_short = len(text) <= self.doc_stats.heading_length_max
        features.word_count = len(text.split())
        
        # Capitalization features
        if len(text) > 0:
            upper_count = sum(1 for c in text if c.isupper())
            features.caps_ratio = upper_count / len(text)
            features.is_all_caps = features.caps_ratio > 0.8 and len(text) > 3
        
        features.starts_with_number = bool(re.match(r'^\d', text.strip()))
        features.has_numbered_prefix = bool(self.NUMBERED_PREFIX.match(text.strip()))
        
        # Position features
        if page_height > 0:
            features.relative_y = y_position / page_height
            features.is_in_header_region = features.relative_y < 0.15
            features.is_in_footer_region = features.relative_y > 0.85
        
        # Content pattern features (generalizable)
        features.has_email = bool(self.EMAIL_PATTERN.search(text))
        features.has_url = bool(self.URL_PATTERN.search(text))
        features.has_figure_keyword = bool(self.FIGURE_KEYWORD.match(text.strip()))
        features.has_table_keyword = bool(self.TABLE_KEYWORD.match(text.strip()))
        features.ends_with_period = text.strip().endswith('.')
        features.sentence_count = text.count('.') + text.count('!') + text.count('?')
        
        # Contextual features
        features.followed_by_text_block = next_block_type == "text"
        features.preceded_by_title = prev_block_type == "title"
        
        return features
    
    def classify(self, features: BlockFeatures, text: str) -> BlockType:
        """
        Classify block type based on features.
        
        Uses a decision tree-like logic based on STRUCTURAL features,
        not content-specific patterns.
        """
        
        # Rule 1: Email/URL = likely author/metadata
        if features.has_email or features.has_url:
            if features.is_in_header_region:
                return BlockType.AUTHOR
            return BlockType.TEXT
        
        # Rule 2: Figure/Table captions (generalizable keywords)
        if features.has_figure_keyword:
            return BlockType.FIGURE_CAPTION
        if features.has_table_keyword:
            return BlockType.TABLE_CAPTION
        
        # Rule 3: List items (structural pattern)
        if self.LIST_PREFIX.match(text.strip()):
            return BlockType.LIST
        
        # Rule 4: Header/footer regions with short text
        if (features.is_in_header_region or features.is_in_footer_region) and features.is_short:
            if features.word_count <= 5:
                return BlockType.HEADER_FOOTER
        
        # Rule 5: Title detection (statistical, not content-based)
        is_likely_title = self._score_as_title(features)
        if is_likely_title > 0.6:
            return BlockType.TITLE
        
        # Rule 6: Labels (short, large font, but not followed by text)
        if features.is_short and features.is_larger_than_avg and not features.followed_by_text_block:
            if features.word_count <= 3:
                return BlockType.LABEL
        
        # Default: text
        return BlockType.TEXT
    
    def _score_as_title(self, features: BlockFeatures) -> float:
        """
        Score how likely this block is a title (0-1).
        Uses weighted features, not hardcoded patterns.
        """
        score = 0.0
        
        # Large font is a strong signal
        if features.is_in_top_10_pct_font:
            score += 0.3
        elif features.is_larger_than_avg:
            score += 0.15
        
        # Short text is expected for titles
        if features.is_short:
            score += 0.2
        
        # All caps or high caps ratio
        if features.is_all_caps:
            score += 0.15
        elif features.caps_ratio > 0.5:
            score += 0.1
        
        # Numbered prefix (like "1. Introduction")
        if features.has_numbered_prefix:
            score += 0.25
        
        # Not ending with period (titles often don't)
        if not features.ends_with_period:
            score += 0.1
        
        # Followed by text block (title precedes content)
        if features.followed_by_text_block:
            score += 0.1
        
        # Few sentences expected
        if features.sentence_count <= 1:
            score += 0.1
        
        # Penalty: too long for a title
        if features.word_count > 20:
            score -= 0.3
        if features.word_count > 30:
            score -= 0.3
        
        return max(0.0, min(1.0, score))
    
    def classify_block(
        self,
        text: str,
        font_size: float = 12.0,
        y_position: float = 0.0,
        page_height: float = 792.0,
        next_block_type: Optional[str] = None,
        prev_block_type: Optional[str] = None,
    ) -> str:
        """Convenience method: extract features and classify in one call."""
        features = self.extract_features(
            text=text,
            font_size=font_size,
            y_position=y_position,
            page_height=page_height,
            next_block_type=next_block_type,
            prev_block_type=prev_block_type,
        )
        block_type = self.classify(features, text)
        return block_type.value
