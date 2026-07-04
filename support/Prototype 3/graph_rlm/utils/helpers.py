"""
Common utility functions for Graph-RLM.

This module contains reusable helper functions used across the system.
"""

import uuid
import time
from pathlib import Path
from functools import wraps
from typing import Callable, Any

from rich.console import Console

console = Console()


def ensure_directory(path: Path) -> Path:
    """
    Ensure a directory exists, creating it if necessary.
    
    Args:
        path: The directory path to ensure.
        
    Returns:
        The same path, guaranteed to exist.
    """
    path.mkdir(parents=True, exist_ok=True)
    return path


def generate_uuid() -> str:
    """
    Generate a unique identifier string.
    
    Returns:
        A UUID4 string.
    """
    return str(uuid.uuid4())


def truncate_text(text: str, max_length: int = 100, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length with an optional suffix.
    
    Args:
        text: The text to truncate.
        max_length: Maximum length of the output.
        suffix: Suffix to append if truncated.
        
    Returns:
        Truncated text.
    """
    if len(text) <= max_length:
        return text
    return text[: max_length - len(suffix)] + suffix


def timer(func: Callable) -> Callable:
    """
    Decorator to measure and log function execution time.
    
    Args:
        func: The function to wrap.
        
    Returns:
        Wrapped function with timing.
    """
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        console.print(f"[dim]⏱ {func.__name__} took {elapsed:.2f}s[/dim]")
        return result
    return wrapper


def clean_text(text: str) -> str:
    """
    Clean and normalize text content.
    
    - Removes excessive whitespace.
    - Strips leading/trailing whitespace.
    
    Args:
        text: Raw text to clean.
        
    Returns:
        Cleaned text.
    """
    # Replace multiple spaces/newlines with single space
    import re
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def chunk_text_simple(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Simple character-based text chunking with overlap.
    
    Args:
        text: Text to chunk.
        chunk_size: Size of each chunk in characters.
        overlap: Overlap between consecutive chunks.
        
    Returns:
        List of text chunks.
    """
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
        
        # Prevent infinite loop if overlap >= chunk_size
        if overlap >= chunk_size:
            start = end
    
    return chunks
