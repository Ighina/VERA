"""
The canonical free-text error record.

Every downstream stage — alignment, clustering, taxonomy induction, baseline
mapping — consumes :class:`ErrorRecord` and nothing else, so it never needs to
know whether an error came from a reviewer, from a taxonomy-free LLM verifier,
or from a taxonomy-guided one.  That is the point: the three conditions of
REVISED_PLAN.md §E2 are only comparable if they emit the same shape.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

# Where the text the error was read from came from.
SOURCES = ("review", "paper")

# Which experimental condition produced the record (REVISED_PLAN.md §E2):
#   mine   — an LLM read ONE reviewer's text and extracted what they reported
#   wild   — an LLM read the paper only, with no taxonomy
#   guided — an LLM read the paper plus a pre-defined baseline taxonomy
#   audit  — a standalone audit of one paper against a taxonomy
#            (:mod:`vera.audit`); same shape as `guided`, but produced outside
#            the corpus experiment, so it is kept distinguishable from it
#   bench  — a benchmark arm on the held-out test set (:mod:`vera.benchmark`);
#            the arm is in `variant` and `source_id`
CONDITIONS = ("mine", "wild", "guided", "audit", "bench")

SEVERITIES = ("fatal", "major", "minor", "cosmetic", "")
VERIFIABILITIES = ("internal", "external", "computational", "")

# Non-error objection kinds (REVISED_PLAN.md §1.2).  Free text is allowed —
# this list only seeds the prompt and normalises the common cases.
OBJECTION_KINDS = (
    "novelty",
    "significance",
    "scope",
    "missing_experiment",
    "clarity",
    "presentation",
    "framing",
    "related_work_coverage",
    "reproducibility_wish",
    "other",
)


@dataclass
class ErrorRecord:
    """One reported error (or, with ``is_error=False``, one non-error objection)."""

    paper_id: str
    source: str            # review | paper
    source_id: str         # reviewer id (R1, R2, ...) or "paper"
    extractor: str         # provider that produced it, e.g. "openai/gpt-4o"
    condition: str         # mine | wild | guided

    claim: str = ""        # one-sentence statement of the error
    description: str = ""  # 1-3 sentences of detail
    location: str = ""     # section / table / equation pointer
    evidence: str = ""     # verbatim quote from the review or the paper

    # The extractor's OWN words for what kind of error this is.  Deliberately
    # unconstrained: this field is the raw material for taxonomy induction.
    error_kind: str = ""

    is_error: bool = True          # False => a non-error objection (§1.2)
    objection_kind: str = ""       # only when is_error is False

    severity: str = ""             # fatal | major | minor | cosmetic
    verifiability: str = ""        # internal | external | computational
    confidence: float = 0.5

    # Guided condition only: the baseline module the extractor chose.
    module_id: str = ""

    # Which system produced this record, when the condition alone does not say:
    # the benchmark arms (:mod:`vera.benchmark`) differ only in the taxonomy
    # they were given, so "guided" is not an identity — "guided under SPOT" is.
    # Empty for mine/wild.  NOTE: deliberately *not* part of compute_id, whose
    # key composition must stay stable across the existing corpus; arms are
    # already distinguished there by ``source_id``.
    variant: str = ""

    error_id: str = ""             # stable hash; filled by __post_init__

    # Free-form extras (paper title, venue, ...) added by the pipeline.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.error_id:
            self.error_id = self.compute_id()

    def compute_id(self) -> str:
        """Stable id from the fields that identify *this* report of an error.

        Includes the extractor and condition: the same error reported by two
        models is two records (alignment, not id collision, is what merges
        them — see :mod:`vera.wild.matching`).
        """
        key = "||".join([
            self.paper_id, self.source, self.source_id,
            self.extractor, self.condition, _normalise(self.claim),
        ])
        return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    @property
    def text(self) -> str:
        """The representation used for embedding and for LLM alignment."""
        parts = [self.claim.strip(), self.description.strip()]
        return " ".join(p for p in parts if p).strip() or self.error_kind.strip()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "ErrorRecord":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in row.items() if k in known})


def _normalise(text: str) -> str:
    """Lowercase, collapse whitespace and drop punctuation, for hashing."""
    return re.sub(r"[^a-z0-9 ]+", "", text.lower()).strip()


def errors_only(records: List[ErrorRecord]) -> List[ErrorRecord]:
    """Keep genuine error reports, dropping non-error objections."""
    return [r for r in records if r.is_error]
