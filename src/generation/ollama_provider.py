"""Ollama LLM provider via raw HTTP (no SDK dependency).

Ollama exposes a simple REST API at localhost:11434.
Using httpx directly keeps it transparent and avoids version churn.
"""

import logging
import httpx

from src.generation.base import LLMProvider

logger = logging.getLogger(__name__)


class OllamaProvider(LLMProvider):
    def __init__(self, model: str = "llama3.2:3b", base_url: str = "http://localhost:11434"):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self._verify_connection()

    def _verify_connection(self) -> None:
        """Check that Ollama is running."""
        try:
            resp = httpx.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m["name"] for m in resp.json().get("models", [])]
            if self.model not in models:
                # Try matching without tag (e.g., "llama3.2:3b" matches "llama3.2:3b")
                base_names = [m.split(":")[0] for m in models]
                if self.model.split(":")[0] not in base_names:
                    logger.warning(
                        f"Model '{self.model}' not found in Ollama. "
                        f"Available: {models}. Pull it with: ollama pull {self.model}"
                    )
            logger.info(f"Connected to Ollama at {self.base_url}, model: {self.model}")
        except httpx.ConnectError:
            raise ConnectionError(
                f"Cannot connect to Ollama at {self.base_url}. "
                "Start it with: ollama serve"
            )

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a response using Ollama's /api/generate endpoint."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # low temp for factual QA
                "num_predict": 1024,
            },
        }
        if system_prompt:
            payload["system"] = system_prompt

        resp = httpx.post(
            f"{self.base_url}/api/generate",
            json=payload,
            timeout=120,  # LLM generation can be slow on CPU
        )
        resp.raise_for_status()
        return resp.json()["response"]

    @property
    def name(self) -> str:
        return f"ollama/{self.model}"
