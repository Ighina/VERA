"""
Google Gemini provider.
"""

from __future__ import annotations

import logging

from google import genai
from google.genai import types as genai_types

from vera.providers.base import BaseProvider, ProviderConfig

logger = logging.getLogger(__name__)


class GeminiProvider(BaseProvider):
    """Chat completions via the Google Gemini API."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._model = config.model or "gemini-2.5-flash"
        self._client = genai.Client(api_key=config.api_key)

    @property
    def name(self) -> str:
        return f"gemini/{self._model}"

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.models.generate_content(
            model=self._model,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=self.config.temperature,
                max_output_tokens=self.config.max_tokens,
                response_mime_type="application/json",
            ),
        )
        return response.text or ""
