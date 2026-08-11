"""
OpenAI provider (GPT-4, GPT-4o, etc.).
"""

from __future__ import annotations

import logging
import threading

from openai import BadRequestError, OpenAI

from vera.providers.base import BaseProvider, ProviderConfig

logger = logging.getLogger(__name__)


class OpenAIProvider(BaseProvider):
    """Chat completions via the OpenAI API."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._model = config.model or "gpt-4o"
        self._client = OpenAI(api_key=config.api_key)
        # The reasoning-era models renamed the token cap and accept only the
        # default temperature.  Both are discovered from the API's own 400 and
        # remembered on the instance, so a corpus run pays for the probe once
        # instead of failing every call — silent per-call failure is especially
        # costly here because the ledger would record those units as done.
        self._token_param = "max_tokens"
        self._send_temperature = True
        # Corpus runs drive one provider instance from many threads, so the
        # probe must be race-free: losing the race has to mean "retry with
        # what the winner learned", never "give up".
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"openai/{self._model}"

    def _tuning(self) -> dict:
        kwargs: dict = {self._token_param: self.config.max_tokens}
        if self._send_temperature:
            kwargs["temperature"] = self.config.temperature
        return kwargs

    def _adapt(self, exc: BadRequestError) -> bool:
        """Drop/rename a rejected parameter. True if it is worth retrying."""
        message = str(exc)
        if "max_tokens" in message and self._token_param == "max_tokens":
            self._token_param = "max_completion_tokens"
            logger.info("%s: switching to max_completion_tokens", self.name)
            return True
        if "temperature" in message and self._send_temperature:
            self._send_temperature = False
            logger.warning(
                "%s: model rejects temperature=%s; using the API default "
                "(sampling is no longer greedy for this provider)",
                self.name, self.config.temperature,
            )
            return True
        return False

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        last: BadRequestError | None = None
        for _ in range(4):
            with self._lock:
                state = (self._token_param, self._send_temperature)
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    **self._tuning(),
                )
                choice = response.choices[0]
                if choice.finish_reason == "length":
                    details = getattr(response.usage, "completion_tokens_details", None)
                    logger.warning(
                        "%s: response truncated at %s=%d (reasoning tokens: %s) — "
                        "raise --max-tokens or this unit yields nothing",
                        self.name, self._token_param, self.config.max_tokens,
                        getattr(details, "reasoning_tokens", "?"),
                    )
                return choice.message.content or ""
            except BadRequestError as exc:
                last = exc
                with self._lock:
                    if (self._token_param, self._send_temperature) != state:
                        continue  # another thread already adapted — retry
                    if not self._adapt(exc):
                        raise
        raise last  # type: ignore[misc]
