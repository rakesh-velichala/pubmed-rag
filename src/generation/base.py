"""Abstract LLM provider interface.

Any LLM backend (Ollama, OpenAI, etc.) implements this interface.
The pipeline never imports a specific provider directly.
"""

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a response given a prompt and optional system prompt."""
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the provider name (e.g., 'ollama/llama3.2:3b')."""
        ...
