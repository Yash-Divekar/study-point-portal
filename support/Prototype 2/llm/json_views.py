"""
JSON view generator for LLM-derived auxiliary views.
Generates summaries, keywords, topics, and questions for chunks.
"""

from typing import Optional
from tqdm import tqdm

from .local_llm import LocalLLM
from memory.models import Chunk, LLMViews
from utils.logging import get_logger

logger = get_logger("JSONViewGenerator")


class JSONViewGenerator:
    """Generates LLM-derived JSON views for document chunks."""
    
    SUMMARY_PROMPT = """Analyze the following text and provide a concise summary in 2-3 sentences.

Text: {text}

Summary:"""

    KEYWORDS_PROMPT = """Extract 5-7 key terms from the following text. Return as a JSON array.

Text: {text}

Keywords (JSON array):"""

    TOPICS_PROMPT = """Identify 2-4 main topics discussed in this text. Return as a JSON array.

Text: {text}

Topics (JSON array):"""

    QUESTIONS_PROMPT = """Generate 3 study questions based on this text. Return as a JSON array.

Text: {text}

Questions (JSON array):"""

    def __init__(self, llm: LocalLLM):
        self.llm = llm
        logger.info("JSONViewGenerator initialized")
    
    def generate_views(self, chunk: Chunk) -> dict:
        """
        Generate all LLM views for a chunk.
        
        Args:
            chunk: Chunk to process
            
        Returns:
            Dictionary with summary, keywords, topics, predefined_questions
        """
        text = chunk.text[:2000]
        
        views = {
            "summary": self._generate_summary(text),
            "keywords": self._generate_keywords(text),
            "topics": self._generate_topics(text),
            "predefined_questions": self._generate_questions(text),
        }
        
        return views
    
    def generate_views_batch(
        self,
        chunks: list[Chunk],
        show_progress: bool = True,
    ) -> list[dict]:
        """
        Generate views for multiple chunks.
        
        Args:
            chunks: List of chunks
            show_progress: Show progress bar
            
        Returns:
            List of view dictionaries
        """
        results = []
        iterator = tqdm(chunks, desc="Generating LLM views") if show_progress else chunks
        
        for chunk in iterator:
            views = self.generate_views(chunk)
            results.append(views)
        
        logger.info(f"Generated views for {len(chunks)} chunks")
        return results
    
    def _generate_summary(self, text: str) -> str:
        """Generate summary for text."""
        if not self.llm.is_available:
            return self._fallback_summary(text)
        
        prompt = self.SUMMARY_PROMPT.format(text=text)
        response = self.llm.generate(prompt)
        return response[:500] if response else self._fallback_summary(text)
    
    def _generate_keywords(self, text: str) -> list[str]:
        """Generate keywords for text."""
        if not self.llm.is_available:
            return self._fallback_keywords(text)
        
        prompt = self.KEYWORDS_PROMPT.format(text=text)
        result = self.llm.generate_json(prompt)
        
        if result and "items" in result:
            return result["items"][:7]
        
        return self._fallback_keywords(text)
    
    def _generate_topics(self, text: str) -> list[str]:
        """Generate topics for text."""
        if not self.llm.is_available:
            return self._fallback_topics(text)
        
        prompt = self.TOPICS_PROMPT.format(text=text)
        result = self.llm.generate_json(prompt)
        
        if result and "items" in result:
            return result["items"][:4]
        
        return self._fallback_topics(text)
    
    def _generate_questions(self, text: str) -> list[str]:
        """Generate study questions for text."""
        if not self.llm.is_available:
            return self._fallback_questions(text)
        
        prompt = self.QUESTIONS_PROMPT.format(text=text)
        result = self.llm.generate_json(prompt)
        
        if result and "items" in result:
            return result["items"][:5]
        
        return self._fallback_questions(text)
    
    def _fallback_summary(self, text: str) -> str:
        """Simple extractive summary fallback."""
        sentences = text.split('. ')
        if len(sentences) <= 2:
            return text[:200]
        return '. '.join(sentences[:2]) + '.'
    
    def _fallback_keywords(self, text: str) -> list[str]:
        """Simple keyword extraction fallback."""
        words = text.lower().split()
        word_freq = {}
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        
        for word in words:
            word = ''.join(c for c in word if c.isalnum())
            if len(word) > 3 and word not in stop_words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        sorted_words = sorted(word_freq.items(), key=lambda x: x[1], reverse=True)
        return [w[0] for w in sorted_words[:5]]
    
    def _fallback_topics(self, text: str) -> list[str]:
        """Simple topic extraction fallback."""
        keywords = self._fallback_keywords(text)
        return keywords[:3] if keywords else ["General topic"]
    
    def _fallback_questions(self, text: str) -> list[str]:
        """Simple question generation fallback."""
        keywords = self._fallback_keywords(text)
        questions = []
        
        if keywords:
            questions.append(f"What is the significance of {keywords[0]}?")
            if len(keywords) > 1:
                questions.append(f"How does {keywords[1]} relate to the main topic?")
            questions.append("What are the key concepts discussed in this section?")
        
        return questions or ["What is the main idea of this passage?"]
