"""
Provider registry — maps provider names to their implementations
and loads configuration from environment variables.

Provider classes are imported lazily so a missing SDK (e.g. google-genai
not installed) only breaks the provider that needs it, not the registry.
"""

from __future__ import annotations

import importlib
import os
from typing import Any, Dict, List, Optional

from vera.providers.base import BaseProvider, ProviderConfig

# ---------------------------------------------------------------------------
# Mapping: provider name → (module, class, default_model, env var for API key)
# ---------------------------------------------------------------------------

_PROVIDER_REGISTRY: Dict[str, Dict[str, Any]] = {
    "openai": {
        "module": "vera.providers.openai_provider",
        "class": "OpenAIProvider",
        "default_model": "gpt-4o",
        "env_key": "OPENAI_API_KEY",
    },
    "deepseek": {
        "module": "vera.providers.deepseek_provider",
        "class": "DeepSeekProvider",
        "default_model": "deepseek-chat",
        "env_key": "DEEPSEEK_API_KEY",
    },
    "gemini": {
        "module": "vera.providers.gemini_provider",
        "class": "GeminiProvider",
        "default_model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
    },
    "claude": {
        "module": "vera.providers.claude_provider",
        "class": "ClaudeProvider",
        "default_model": "claude-sonnet-5",
        # Either name works; the official SDK variable is the fallback.
        "env_key": ("ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"),
    },
    # Offline deterministic annotator for testing the pipeline end-to-end.
    # Excluded from list_providers() so it never runs unless requested.
    "mock": {
        "module": "vera.providers.mock_provider",
        "class": "MockProvider",
        "default_model": "mock",
        "env_key": None,
        "hidden": True,
    },
}


def list_providers(*, include_hidden: bool = False) -> List[str]:
    """Return the names of all known (non-hidden) providers."""
    return [
        name
        for name, entry in _PROVIDER_REGISTRY.items()
        if include_hidden or not entry.get("hidden")
    ]


def _key_from_env(entry: Dict[str, Any]) -> str:
    """First non-empty value among the entry's accepted env var name(s)."""
    env_key = entry.get("env_key")
    if not env_key:
        return ""
    names = (env_key,) if isinstance(env_key, str) else tuple(env_key)
    return next((os.environ[n] for n in names if os.environ.get(n)), "")


def create_provider(
    name: str,
    *,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    extra: Optional[Dict[str, Any]] = None,
) -> BaseProvider:
    """Create a provider instance by name.

    API keys are resolved in this order:
    1. Explicit ``api_key`` argument
    2. Environment variable (``OPENAI_API_KEY``, ``DEEPSEEK_API_KEY``, etc.)
    3. Falls back to empty string (provider raises on use if needed)
    """
    entry = _PROVIDER_REGISTRY.get(name.lower())
    if entry is None:
        raise ValueError(
            f"Unknown provider '{name}'. Known: {list_providers(include_hidden=True)}"
        )

    resolved_key = api_key or _key_from_env(entry)
    resolved_model = model or entry["default_model"]

    config = ProviderConfig(
        model=resolved_model,
        api_key=resolved_key,
        temperature=temperature,
        max_tokens=max_tokens,
        extra=extra or {},
    )

    module = importlib.import_module(entry["module"])
    cls = getattr(module, entry["class"])
    return cls(config)


def create_providers_from_env(
    *,
    names: Optional[List[str]] = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> List[BaseProvider]:
    """Create all configured providers whose API keys are available."""
    if names is None:
        names = list_providers()

    providers: List[BaseProvider] = []
    for name in names:
        cfg = _PROVIDER_REGISTRY[name]
        if cfg.get("env_key") and not _key_from_env(cfg):
            continue  # skip providers without credentials
        providers.append(
            create_provider(name, temperature=temperature, max_tokens=max_tokens)
        )
    return providers
