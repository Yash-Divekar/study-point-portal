"""
Document-level statistics for adaptive thresholds.
Learns from each document to avoid hardcoded magic numbers.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from utils.logging import get_logger

logger = get_logger("DocumentStats")


@dataclass
class DocumentStats:
    """
    Computes document-level statistics for adaptive classification.
    
    Instead of hardcoded thresholds like "font > 14", we compute
    thresholds FROM the document itself (e.g., "font > 90th percentile").
    """
    
    # Font statistics
    font_mean: float = 0.0
    font_std: float = 0.0
    font_median: float = 0.0
    font_p75: float = 0.0
    font_p90: float = 0.0
    
    # Text length statistics
    length_mean: float = 0.0
    length_std: float = 0.0
    length_median: float = 0.0
    length_p25: float = 0.0  # Short blocks (likely headings)
    
    # Position statistics
    page_height: float = 792.0  # Default letter size
    header_region: float = 0.15  # Top 15% of page
    footer_region: float = 0.85  # Bottom 15% of page
    
    # Content statistics
    avg_words_per_block: float = 0.0
    avg_caps_ratio: float = 0.0
    
    # Computed thresholds (adaptive)
    heading_font_threshold: float = 0.0
    heading_length_max: float = 0.0
    
    def compute(self, blocks: list) -> "DocumentStats":
        """
        Compute statistics from a list of blocks.
        Each block should have: text, font_size (or be extractable).
        """
        if not blocks:
            logger.warning("No blocks to compute stats from")
            return self
        
        # Extract features
        font_sizes = []
        lengths = []
        caps_ratios = []
        word_counts = []
        
        for block in blocks:
            text = getattr(block, "text", "") or ""
            font_size = getattr(block, "avg_font_size", 12.0)
            
            if isinstance(font_size, (int, float)) and font_size > 0:
                font_sizes.append(font_size)
            
            if text:
                lengths.append(len(text))
                words = text.split()
                word_counts.append(len(words))
                
                if len(text) > 0:
                    upper_count = sum(1 for c in text if c.isupper())
                    caps_ratios.append(upper_count / len(text))
        
        # Compute font statistics
        if font_sizes:
            self.font_mean = float(np.mean(font_sizes))
            self.font_std = float(np.std(font_sizes))
            self.font_median = float(np.median(font_sizes))
            self.font_p75 = float(np.percentile(font_sizes, 75))
            self.font_p90 = float(np.percentile(font_sizes, 90))
        
        # Compute length statistics
        if lengths:
            self.length_mean = float(np.mean(lengths))
            self.length_std = float(np.std(lengths))
            self.length_median = float(np.median(lengths))
            self.length_p25 = float(np.percentile(lengths, 25))
        
        # Compute content statistics
        if word_counts:
            self.avg_words_per_block = float(np.mean(word_counts))
        if caps_ratios:
            self.avg_caps_ratio = float(np.mean(caps_ratios))
        
        # Compute adaptive thresholds
        self._compute_thresholds()
        
        logger.info(f"DocStats: font_mean={self.font_mean:.1f}, font_p90={self.font_p90:.1f}, "
                   f"length_mean={self.length_mean:.0f}, heading_threshold={self.heading_font_threshold:.1f}")
        
        return self
    
    def _compute_thresholds(self) -> None:
        """Compute adaptive thresholds based on statistics."""
        # Heading = larger than 75th percentile font
        # But at least 1 std above mean
        self.heading_font_threshold = max(
            self.font_p75,
            self.font_mean + self.font_std * 0.5
        )
        
        # Headings are typically short
        # Use 25th percentile or a reasonable max
        self.heading_length_max = min(
            self.length_p25 * 2 if self.length_p25 > 0 else 100,
            200  # Absolute max for any heading
        )
    
    def is_likely_heading_by_font(self, font_size: float) -> bool:
        """Check if font size suggests a heading."""
        return font_size >= self.heading_font_threshold
    
    def is_likely_heading_by_length(self, text: str) -> bool:
        """Check if text length suggests a heading."""
        return len(text) <= self.heading_length_max
    
    def get_font_zscore(self, font_size: float) -> float:
        """Get z-score for font size (how unusual is it?)."""
        if self.font_std == 0:
            return 0.0
        return (font_size - self.font_mean) / self.font_std
    
    def get_length_zscore(self, length: int) -> float:
        """Get z-score for text length."""
        if self.length_std == 0:
            return 0.0
        return (length - self.length_mean) / self.length_std
    
    def is_in_header_region(self, y_position: float) -> bool:
        """Check if y-position is in the header region of page."""
        relative_y = y_position / self.page_height
        return relative_y < self.header_region
    
    def is_in_footer_region(self, y_position: float) -> bool:
        """Check if y-position is in the footer region of page."""
        relative_y = y_position / self.page_height
        return relative_y > self.footer_region
