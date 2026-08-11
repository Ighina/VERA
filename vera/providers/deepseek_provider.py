"""
DeepSeek provider.

Uses the DeepSeek API (compatible with the OpenAI client).
"""

from __future__ import annotations

import logging

from openai import OpenAI

from vera.providers.base import BaseProvider, ProviderConfig

logger = logging.getLogger(__name__)

DEEPSEEK_BASE_URL = "https://api.deepseek.com"


class DeepSeekProvider(BaseProvider):
    """Chat completions via the DeepSeek API."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._model = config.model or "deepseek-chat"
        base_url = config.extra.get("base_url", DEEPSEEK_BASE_URL)
        self._client = OpenAI(api_key=config.api_key, base_url=base_url)

    @property
    def name(self) -> str:
        return f"deepseek/{self._model}"

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            # A truncated reply is unparseable JSON, which downstream is
            # indistinguishable from "this paper has no errors".  Reasoning
            # models spend the budget before answering, so say so loudly.
            details = getattr(response.usage, "completion_tokens_details", None)
            logger.warning(
                "%s: response truncated at max_tokens=%d (reasoning tokens: %s) — "
                "raise --max-tokens or this unit yields nothing",
                self.name, self.config.max_tokens,
                getattr(details, "reasoning_tokens", "?"),
            )
        return choice.message.content or ""
