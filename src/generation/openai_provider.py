"""OpenAI LLM provider using the official SDK."""

import logging
from openai import OpenAI

from src.generation.base import LLMProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider):
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        if not api_key:
            raise ValueError(
                "OpenAI API key required. Set OPENAI_API_KEY in .env"
            )
        self.model = model
        self.client = OpenAI(api_key=api_key)
        logger.info(f"Initialized OpenAI provider, model: {self.model}")

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate a response using OpenAI chat completions."""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.1,
            max_tokens=1024,
        )
        return response.choices[0].message.content

    @property
    def name(self) -> str:
        return f"openai/{self.model}"
