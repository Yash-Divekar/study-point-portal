"""
Local LLM wrapper using Hugging Face transformers.
Provides text generation for JSON view augmentation.
"""

from typing import Optional
import json

from utils.logging import get_logger

logger = get_logger("LocalLLM")


class LocalLLM:
    """Local LLM using Hugging Face transformers for CPU inference."""
    
    def __init__(
        self,
        model_name: str = "microsoft/phi-2",
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        device: str = "cpu",
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.model = None
        self.tokenizer = None
        self._initialized = False
        logger.info(f"LocalLLM configured: {model_name} on {device}")
    
    def _lazy_init(self) -> None:
        """Lazy initialize the model and tokenizer."""
        if self._initialized:
            return
        
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            logger.info(f"Loading model {self.model_name}...")
            
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map=self.device,
                trust_remote_code=True,
                low_cpu_mem_usage=True,
            )
            
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            self._initialized = True
            logger.info("Model loaded successfully")
            
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self._initialized = True
    
    def generate(self, prompt: str) -> str:
        """
        Generate text completion.
        
        Args:
            prompt: Input prompt
            
        Returns:
            Generated text
        """
        self._lazy_init()
        
        if self.model is None or self.tokenizer is None:
            return self._fallback_generate(prompt)
        
        try:
            import torch
            
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=1024,
            )
            
            with torch.no_grad():
                outputs = self.model.generate(
                    inputs.input_ids,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            
            generated = self.tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )
            
            return generated.strip()
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            return self._fallback_generate(prompt)
    
    def _fallback_generate(self, prompt: str) -> str:
        """Fallback generation using simple heuristics."""
        logger.warning("Using fallback generation (no LLM available)")
        
        if "summary" in prompt.lower():
            return "Summary not available (LLM not loaded)"
        elif "keyword" in prompt.lower():
            return '["keyword1", "keyword2", "keyword3"]'
        elif "topic" in prompt.lower():
            return '["topic1", "topic2"]'
        elif "question" in prompt.lower():
            return '["What is the main concept?", "How does this apply?"]'
        
        return "Generation not available"
    
    def generate_json(self, prompt: str) -> Optional[dict]:
        """
        Generate and parse JSON response.
        
        Args:
            prompt: Input prompt expecting JSON output
            
        Returns:
            Parsed JSON dict or None
        """
        response = self.generate(prompt)
        
        try:
            start = response.find('{')
            end = response.rfind('}') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                return json.loads(json_str)
        except json.JSONDecodeError:
            pass
        
        try:
            start = response.find('[')
            end = response.rfind(']') + 1
            
            if start >= 0 and end > start:
                json_str = response[start:end]
                return {"items": json.loads(json_str)}
        except json.JSONDecodeError:
            pass
        
        return None
    
    @property
    def is_available(self) -> bool:
        """Check if LLM is available."""
        self._lazy_init()
        return self.model is not None
