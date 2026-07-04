# Intelligence Module - ML-based Document Understanding
from .document_stats import DocumentStats
from .block_classifier import BlockClassifier
from .heading_detector import HeadingDetector

__all__ = [
    "DocumentStats",
    "BlockClassifier", 
    "HeadingDetector",
]
