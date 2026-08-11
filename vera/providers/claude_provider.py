"""
Anthropic Claude provider.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict

from anthropic import Anthropic, BadRequestError

from vera.providers.base import BaseProvider, ProviderConfig

logger = logging.getLogger(__name__)


class ClaudeProvider(BaseProvider):
    """Chat completions via the Anthropic Claude API."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._model = config.model or "claude-sonnet-5"
        base_url = config.extra.get("base_url")
        kwargs: Dict[str, Any] = {"api_key": config.api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = Anthropic(**kwargs)  # type: ignore[arg-type]
        # temperature is deprecated on the newer models, which reject the
        # request outright.  Learn that from the first 400 and drop it for the
        # rest of the run rather than failing every call.
        self._send_temperature = True
        # See OpenAIProvider: the probe runs under concurrency, so a thread
        # that loses the race must retry with the winner's setting.
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"claude/{self._model}"

    def _create(self, system_prompt: str, user_prompt: str):
        kwargs: Dict[str, Any] = {
            "model": self._model,
            "max_tokens": self.config.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self._send_temperature:
            kwargs["temperature"] = self.config.temperature
        # Stream unconditionally: at the token budgets a reasoning model needs,
        # the SDK refuses a plain create() because the request could outlast its
        # 10-minute non-streaming ceiling.  get_final_message() reassembles the
        # same Message object, so callers see no difference.
        with self._client.messages.stream(**kwargs) as stream:
            return stream.get_final_message()

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        response = None
        for _ in range(3):
            with self._lock:
                state = self._send_temperature
            try:
                response = self._create(system_prompt, user_prompt)
                break
            except BadRequestError as exc:
                with self._lock:
                    if self._send_temperature != state:
                        continue  # another thread already adapted — retry
                    if "temperature" not in str(exc) or not self._send_temperature:
                        raise
                    self._send_temperature = False
                logger.warning(
                    "%s: model rejects temperature=%s; using the API default "
                    "(sampling is no longer greedy for this provider)",
                    self.name, self.config.temperature,
                )
        if response is None:
            raise RuntimeError(f"{self.name}: exhausted parameter adaptation retries")
        # Claude returns content blocks
        raw = ""
        for block in response.content:
            if block.type == "text":
                raw += block.text
        return raw
