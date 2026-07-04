"""
LLM Client abstraction for Graph-RLM.

This module provides a unified interface to different LLM providers.
Single Responsibility: Generate text completions from LLMs.
"""

from abc import ABC, abstractmethod
from typing import Any

from rich.console import Console

from graph_rlm.config.settings import settings

console = Console()


class LLMClient(ABC):
    """
    Abstract base class for LLM clients.
    
    Provides a unified interface for text generation across providers.
    """
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """
        Generate a text completion.
        
        Args:
            prompt: The user prompt.
            system_prompt: Optional system instructions.
            temperature: Creativity parameter (0-1).
            max_tokens: Maximum output tokens.
            
        Returns:
            Generated text.
        """
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if the LLM backend is available."""
        pass


class OllamaClient(LLMClient):
    """
    LLM client for Ollama (local models).
    
    Uses the Ollama REST API to interact with locally hosted models.
    """
    
    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
    ) -> None:
        """
        Initialize Ollama client.
        
        Args:
            model: Model name (e.g., 'llama3').
            base_url: Ollama server URL.
        """
        self.model = model or settings.ollama_model
        self.base_url = base_url or settings.ollama_base_url
        self._client = None
    
    def _get_client(self) -> Any:
        """Lazy-load the Ollama client."""
        if self._client is None:
            try:
                import ollama
                self._client = ollama.Client(host=self.base_url)
            except ImportError:
                raise ImportError(
                    "ollama package not installed. Run: pip install ollama"
                )
        return self._client
    
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Generate text using Ollama."""
        client = self._get_client()
        
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = client.chat(
            model=self.model,
            messages=messages,
            options={
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        )
        
        return response["message"]["content"]
    
    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            client = self._get_client()
            client.list()
            return True
        except Exception:
            return False


class GeminiClient(LLMClient):
    """
    LLM client for Google Gemini (API-based).
    
    Uses the Google Generative AI SDK.
    """
    
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        """
        Initialize Gemini client.
        
        Args:
            model: Model name (e.g., 'gemini-1.5-flash').
            api_key: Google API key.
        """
        self.model_name = model or settings.gemini_model
        self.api_key = api_key or settings.gemini_api_key
        self._model = None
    
    def _get_model(self) -> Any:
        """Lazy-load the Gemini model."""
        if self._model is None:
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                self._model = genai.GenerativeModel(self.model_name)
            except ImportError:
                raise ImportError(
                    "google-generativeai not installed. "
                    "Run: pip install google-generativeai"
                )
        return self._model
    
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 1024,
    ) -> str:
        """Generate text using Gemini."""
        model = self._get_model()
        
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"
        
        response = model.generate_content(
            full_prompt,
            generation_config={
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            },
        )
        
        return response.text
    
    def is_available(self) -> bool:
        """Check if Gemini API is configured."""
        return bool(self.api_key)


def get_llm_client(provider: str | None = None) -> LLMClient:
    """
    Factory function to get the appropriate LLM client.
    
    Args:
        provider: 'ollama' or 'gemini'. Uses settings if None.
        
    Returns:
        Configured LLMClient instance.
        
    Raises:
        ValueError: If provider is unknown.
    """
    provider = provider or settings.llm_provider
    
    if provider == "ollama":
        client = OllamaClient()
        if client.is_available():
            console.print("[green]✓[/green] Using Ollama (local)")
            return client
        console.print("[yellow]⚠[/yellow] Ollama not available")
    
    if provider == "gemini" or not OllamaClient().is_available():
        if settings.gemini_api_key:
            console.print("[green]✓[/green] Using Gemini (API)")
            return GeminiClient()
        console.print("[yellow]⚠[/yellow] Gemini API key not configured")
    
    raise ValueError(
        f"No LLM available. Configure Ollama or set GEMINI_API_KEY."
    )
