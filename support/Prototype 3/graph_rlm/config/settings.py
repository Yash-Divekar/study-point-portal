"""
Settings and configuration for Graph-RLM.

This module defines all configurable parameters for the system.
Uses Pydantic for validation and environment variable loading.
"""

from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables or .env file.
    
    Attributes:
        llm_provider: Which LLM to use ('ollama' or 'gemini').
        ollama_model: Model name for Ollama (e.g., 'llama3').
        gemini_api_key: API key for Google Gemini (optional).
        embedding_model: HuggingFace model for embeddings.
        chunk_size: Default chunk size in characters.
        chunk_overlap: Overlap between chunks in characters.
        data_dir: Directory for storing persistent data.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
    # --- LLM Configuration ---
    llm_provider: Literal["ollama", "gemini"] = "ollama"
    ollama_model: str = "llama3"
    ollama_base_url: str = "http://localhost:11434"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-1.5-flash"
    
    # --- Embedding Configuration ---
    embedding_model: str = "all-MiniLM-L6-v2"
    
    # --- Chunking Configuration ---
    chunk_size: int = 500
    chunk_overlap: int = 50
    
    # --- Storage Configuration ---
    data_dir: Path = Path("./data")
    vector_db_dir: str = "chroma_db"
    graph_file: str = "knowledge_graph.json"
    
    # --- Retrieval Configuration ---
    top_k_results: int = 5
    graph_neighbor_depth: int = 1
    
    @property
    def chroma_persist_dir(self) -> Path:
        """Full path to ChromaDB persistence directory."""
        return self.data_dir / self.vector_db_dir
    
    @property
    def graph_persist_path(self) -> Path:
        """Full path to graph persistence file."""
        return self.data_dir / self.graph_file


# Singleton instance for global access
settings = Settings()
