"""
Semantic heading detector using embeddings.
Zero-shot classification: "Is this text a section heading?"
Works on ANY language and ANY document type.
"""

import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass

from utils.logging import get_logger

logger = get_logger("HeadingDetector")


@dataclass
class HeadingScore:
    """Scores for heading classification."""
    heading_score: float  # 0-1, higher = more likely heading
    author_score: float   # 0-1, higher = more likely author info
    content_score: float  # 0-1, higher = more likely body content
    predicted_type: str
    confidence: float


class HeadingDetector:
    """
    Semantic heading detector using sentence embeddings.
    
    Key principle: Zero-shot classification via embedding similarity.
    No hardcoded lists of section names - works on any document.
    """
    
    # Semantic anchors for classification
    HEADING_ANCHORS = [
        "This is a section heading or chapter title",
        "Section title of a document",
        "Main heading of a section",
    ]
    
    AUTHOR_ANCHORS = [
        "Author name and affiliation",
        "Contact information email address",
        "Person's name at a university",
    ]
    
    CONTENT_ANCHORS = [
        "This is a paragraph of body text content",
        "Regular text content in a document",
        "Information and explanation in paragraph form",
    ]
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self._initialized = False
        
        # Pre-computed anchor embeddings
        self._heading_embeddings = None
        self._author_embeddings = None
        self._content_embeddings = None
        
        logger.info("HeadingDetector initialized (zero-shot semantic classification)")
    
    def _lazy_init(self) -> None:
        """Lazy initialize the embedding model and anchor embeddings."""
        if self._initialized:
            return
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            
            # Pre-compute anchor embeddings
            self._heading_embeddings = self.model.encode(
                self.HEADING_ANCHORS, normalize_embeddings=True
            )
            self._author_embeddings = self.model.encode(
                self.AUTHOR_ANCHORS, normalize_embeddings=True
            )
            self._content_embeddings = self.model.encode(
                self.CONTENT_ANCHORS, normalize_embeddings=True
            )
            
            self._initialized = True
            logger.info(f"Loaded embedding model: {self.model_name}")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            self._initialized = True  # Prevent retries
    
    def classify(self, text: str) -> HeadingScore:
        """
        Classify text using zero-shot semantic similarity.
        
        Compares text embedding to semantic anchors for:
        - Headings
        - Author info
        - Body content
        """
        self._lazy_init()
        
        if self.model is None:
            return HeadingScore(
                heading_score=0.0,
                author_score=0.0,
                content_score=0.0,
                predicted_type="text",
                confidence=0.0,
            )
        
        # Get embedding for input text
        text_embedding = self.model.encode(text, normalize_embeddings=True)
        
        # Compute similarity to each anchor type
        heading_score = self._compute_max_similarity(text_embedding, self._heading_embeddings)
        author_score = self._compute_max_similarity(text_embedding, self._author_embeddings)
        content_score = self._compute_max_similarity(text_embedding, self._content_embeddings)
        
        # Determine predicted type
        scores = {
            "title": heading_score,
            "author": author_score,
            "text": content_score,
        }
        predicted_type = max(scores, key=scores.get)
        confidence = scores[predicted_type]
        
        return HeadingScore(
            heading_score=heading_score,
            author_score=author_score,
            content_score=content_score,
            predicted_type=predicted_type,
            confidence=confidence,
        )
    
    def _compute_max_similarity(
        self,
        text_embedding: np.ndarray,
        anchor_embeddings: np.ndarray,
    ) -> float:
        """Compute maximum cosine similarity to anchor embeddings."""
        similarities = np.dot(anchor_embeddings, text_embedding)
        return float(np.max(similarities))
    
    def is_heading(self, text: str, threshold: float = 0.5) -> Tuple[bool, float]:
        """
        Check if text is likely a heading.
        
        Returns:
            (is_heading, confidence)
        """
        scores = self.classify(text)
        
        # Must be more heading-like than content-like
        is_heading = (
            scores.heading_score > threshold and
            scores.heading_score > scores.content_score and
            scores.heading_score > scores.author_score
        )
        
        return is_heading, scores.heading_score
    
    def is_author_block(self, text: str, threshold: float = 0.5) -> Tuple[bool, float]:
        """
        Check if text is likely author information.
        
        Returns:
            (is_author, confidence)
        """
        scores = self.classify(text)
        
        is_author = (
            scores.author_score > threshold and
            scores.author_score > scores.content_score
        )
        
        return is_author, scores.author_score
    
    def get_heading_level(self, text: str, font_zscore: float = 0.0) -> int:
        """
        Estimate heading level (1-4) based on semantic and font features.
        
        Level 1: Main sections (Introduction, Conclusion)
        Level 2: Subsections
        Level 3: Sub-subsections
        Level 4: Minor headings
        """
        scores = self.classify(text)
        
        if scores.heading_score < 0.4:
            return 0  # Not a heading
        
        # Base level on font size (if available)
        if font_zscore > 1.5:
            base_level = 1
        elif font_zscore > 0.5:
            base_level = 2
        else:
            base_level = 3
        
        # Adjust based on text patterns (without hardcoding specific words)
        text_lower = text.lower().strip()
        
        # Numbered sections suggest level
        import re
        if re.match(r'^\d+\s+[a-z]', text_lower):  # "1 introduction"
            return 2
        if re.match(r'^\d+\.\d+\s+', text_lower):  # "1.1 background"
            return 3
        if re.match(r'^\d+\.\d+\.\d+\s+', text_lower):  # "1.1.1 details"
            return 4
        if re.match(r'^[a-z]\.\d+\s+', text_lower):  # "a.1 appendix"
            return 3
        
        return base_level
