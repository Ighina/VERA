"""
Abstract base for LLM providers.

Every provider implements a single low-level ``_complete`` call (one
system + user prompt → raw text).  The two high-level operations are
implemented here once, on top of it:

- ``extract_errors``: legacy free-form error extraction (zero or more
  findings per paper).
- ``annotate``: per-module weak labeling.  For *every* taxonomy module
  the annotator judges (a) whether the review flags such an error and
  (b) whether it is actually grounded in the paper, producing one
  :class:`CategoryAnnotation` per module.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List

from vera.providers import prompts

logger = logging.getLogger(__name__)


@dataclass
class ErrorResult:
    """A single error found by a provider (legacy free-form extraction)."""

    paper_id: str
    provider: str
    error_type: str          # taxonomy module id, e.g. "reproducibility"
    error_name: str          # human-readable module name
    location: str            # section / paragraph reference in the paper
    rationale: str           # why the provider considers this an error
    confidence: float = 1.0  # 0-1 confidence score (provider-specific)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Allowed values for CategoryAnnotation.label
LABELS = ("present", "absent", "unverifiable")


@dataclass
class CategoryAnnotation:
    """Weak label for one (paper, taxonomy module, annotator) triple.

    ``label`` semantics:
      - ``present``:      the error type is grounded in the paper text
      - ``absent``:       no evidence of this error type
      - ``unverifiable``: the review flags it (or it is suspected) but it
                          cannot be verified from the paper text alone
                          (e.g. it would require running code or checking
                          external literature)
    """

    paper_id: str
    provider: str
    module_id: str
    module_name: str
    label: str                    # present | absent | unverifiable
    review_flags: bool = False    # does the review raise this error type?
    review_evidence: str = ""     # quote(s) from the review
    paper_evidence: str = ""      # quote(s)/pointer(s) from the paper
    location: str = ""            # section / paragraph in the paper
    severity: str = ""            # fatal | major | minor | cosmetic ("" if absent)
    rationale: str = ""
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProviderConfig:
    """Configuration passed to a provider constructor."""

    model: str = ""
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 4096
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseProvider(ABC):
    """Interface every LLM provider must implement."""

    def __init__(self, config: ProviderConfig):
        self.config = config

    @property
    @abstractmethod
    def name(self) -> str:
        """Short provider identifier, e.g. 'openai', 'deepseek', 'gemini', 'claude'."""
        ...

    @abstractmethod
    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        """Run one chat completion and return the raw text response.

        Implementations should request JSON output where the API supports
        it, and raise on unrecoverable API errors (the callers here catch
        and log them).
        """
        ...

    # ------------------------------------------------------------------
    # High-level operations (shared across providers)
    # ------------------------------------------------------------------

    def complete(self, system_prompt: str, user_prompt: str, *, context: str = "") -> str:
        """Public, failure-tolerant single completion.

        Returns the raw response, or ``""`` when the call fails.  Used by the
        "in the wild" stages (:mod:`vera.wild`, :mod:`vera.cluster`), where one
        bad call must degrade that item only, not abort a corpus run.
        """
        try:
            return self._complete(system_prompt, user_prompt)
        except Exception:
            logger.exception("%s API call failed%s", self.name, f" for {context}" if context else "")
            return ""

    def extract_errors(
        self,
        paper_id: str,
        paper_text: str,
        review_text: str,
        taxonomy: List[Dict[str, Any]],
    ) -> List[ErrorResult]:
        """Free-form extraction: return zero or more error findings."""
        system_prompt = prompts.build_system_prompt(taxonomy)
        user_prompt = prompts.build_user_prompt(paper_text, review_text)
        try:
            raw = self._complete(system_prompt, user_prompt)
        except Exception:
            logger.exception("%s API call failed for %s", self.name, paper_id)
            return []
        parsed = prompts.parse_response(raw, paper_id, self.name)
        return [ErrorResult(**p) for p in parsed]

    def annotate(
        self,
        paper_id: str,
        paper_text: str,
        review_text: str,
        taxonomy: List[Dict[str, Any]],
    ) -> List[CategoryAnnotation]:
        """Weak labeling: return exactly one annotation per taxonomy module.

        Modules the model omitted (or that failed to parse) are filled in
        as ``absent`` with confidence 0 so downstream aggregation always
        sees a complete paper × module grid.
        """
        system_prompt = prompts.build_annotation_system_prompt(taxonomy)
        user_prompt = prompts.build_user_prompt(paper_text, review_text)
        try:
            raw = self._complete(system_prompt, user_prompt)
        except Exception:
            logger.exception("%s API call failed for %s", self.name, paper_id)
            raw = ""
        parsed = prompts.parse_annotation_response(raw, paper_id, self.name, taxonomy)
        return [CategoryAnnotation(**p) for p in parsed]
