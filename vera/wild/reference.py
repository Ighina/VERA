"""
Building the reviewer reference from the mined ("mine") records.

The mining stage produces one record per (paper, reviewer, extractor model):
three models reading the same review produce three readings of it.  Those
readings are *not* three pieces of evidence about the paper — they are three
noisy transcriptions of one reviewer's claim.  Using them directly as the
reference triples a reviewer who was read consistently, and lets one model's
hallucinated "reported error" enter the ground truth unchallenged.

So the reference is built in two passes, and the order matters:

    pass 1 — group by REVIEWER, align across EXTRACTORS.
             Question: what did this reviewer actually report?
             An item survives when enough extractors independently read it out
             of that review (``agreement``: union / majority / all).  Its
             error-vs-non-error status is voted on too, since models disagree
             about whether a complaint is truth-apt.

    pass 2 — group by PAPER, align across REVIEWERS.
             Question: which distinct errors does this paper have, according to
             its reviewers?  Support is now measured in reviewers, which is the
             unit that means something: two models agreeing is a transcription
             fact, two reviewers agreeing is evidence.

The output — one :class:`ReferenceError` per distinct reviewer-reported error,
with reviewer support attached — is what :mod:`vera.wild.evaluate` scores the
LLM verifiers against.

Nothing here says a reference error is *true*.  It is what reviewers claimed,
de-duplicated; REVISED_PLAN.md's precision study is what discounts it.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from vera.wild.matching import Matcher, align_groups
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

AGREEMENT_POLICIES = ("union", "majority", "all")
DEFAULT_AGREEMENT = "majority"


@dataclass
class ReferenceError:
    """One distinct error reported by one or more reviewers of a paper."""

    reference_id: str
    paper_id: str
    claim: str = ""
    description: str = ""
    location: str = ""
    evidence: str = ""
    error_kind: str = ""
    severity: str = ""
    verifiability: str = ""
    is_error: bool = True

    reviewers: List[str] = field(default_factory=list)
    extractors: List[str] = field(default_factory=list)
    member_ids: List[str] = field(default_factory=list)
    # error_id of the record that represents this reference error; the matcher
    # aligns verifier findings against *these* records.
    representative_id: str = ""
    # Per reviewer: how many extractors read this item out of that review.
    extractor_support: Dict[str, int] = field(default_factory=dict)
    confidence: float = 0.5

    @property
    def n_reviewers(self) -> int:
        return len(self.reviewers)

    def to_dict(self) -> Dict[str, Any]:
        return {**asdict(self), "n_reviewers": self.n_reviewers}

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "ReferenceError":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in row.items() if k in known})


def read_reference(path: str | Path) -> List["ReferenceError"]:
    """Read a ``reference.jsonl``.

    Iterates the file rather than using ``str.splitlines()``: splitlines also
    breaks on U+2028, U+0085 and form feed, which JSON does *not* escape and
    which PDF-extracted evidence quotes genuinely contain — so splitlines turns
    one record into two unparseable halves.
    """
    path = Path(path)
    if not path.is_file():
        return []
    out: List[ReferenceError] = []
    with open(path, encoding="utf-8", newline="") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(ReferenceError.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                logger.warning("Bad reference row at %s:%d — skipped", path, line_no)
    return out


def required_support(n_extractors: int, agreement: str) -> int:
    """How many extractors must report an item for it to enter the reference."""
    if agreement == "union":
        return 1
    if agreement == "all":
        return max(1, n_extractors)
    if agreement == "majority":
        # With two extractors "majority" is both of them: a 1-of-2 item has no
        # corroboration at all, and calling that a majority would make the
        # policy identical to union.
        return max(1, math.ceil(n_extractors / 2)) if n_extractors != 2 else 2
    raise ValueError(f"Unknown agreement policy {agreement!r}. Known: {AGREEMENT_POLICIES}")


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------


def build_reference(
    records: Sequence[ErrorRecord],
    matcher: Matcher,
    *,
    agreement: str = DEFAULT_AGREEMENT,
    include_related: bool = False,
    units: Optional[Iterable[Tuple[str, str, str, str]]] = None,
    errors_only: bool = True,
) -> Tuple[List[ReferenceError], Dict[str, Any]]:
    """Aggregate mined records into the reviewer reference.

    Parameters
    ----------
    units:
        The completed work units (``errors.units.jsonl``).  They give the
        *denominator* for the agreement vote: an extractor that ran on a review
        and legitimately found nothing must still count as having voted, or a
        review that only one model found anything in would look unanimous.
    """
    mine = [r for r in records if r.condition == "mine"]
    if not mine:
        return [], {"error": "no 'mine' records — run the mining stage first"}

    ran: Dict[Tuple[str, str], Set[str]] = defaultdict(set)
    for unit in units or []:
        paper_id, condition, source_id, extractor = unit
        if condition == "mine":
            ran[(paper_id, source_id)].add(extractor)

    by_paper: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in mine:
        by_paper[r.paper_id].append(r)

    reference: List[ReferenceError] = []
    stats = _Stats(agreement=agreement)

    for i, (paper_id, paper_records) in enumerate(sorted(by_paper.items()), 1):
        reference.extend(
            _reference_for_paper(
                paper_id, paper_records, matcher,
                agreement=agreement, include_related=include_related,
                ran=ran, stats=stats, errors_only=errors_only,
            )
        )
        if i % 25 == 0:
            logger.info("Reference: %d/%d papers", i, len(by_paper))

    logger.info(
        "Reference: %d distinct reviewer-reported error(s) over %d papers "
        "(agreement=%s)", len(reference), len(by_paper), agreement,
    )
    return reference, stats.report(reference)


def _reference_for_paper(
    paper_id: str,
    records: List[ErrorRecord],
    matcher: Matcher,
    *,
    agreement: str,
    include_related: bool,
    ran: Dict[Tuple[str, str], Set[str]],
    stats: "_Stats",
    errors_only: bool,
) -> List[ReferenceError]:
    by_id = {r.error_id: r for r in records}

    # ---- pass 1: within each reviewer, align across extractors -------------
    by_reviewer: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        by_reviewer[r.source_id].append(r)

    reviewer_items: Dict[str, List[Dict[str, Any]]] = {}
    for reviewer, reviewer_records in by_reviewer.items():
        by_extractor: Dict[str, List[ErrorRecord]] = defaultdict(list)
        for r in reviewer_records:
            by_extractor[r.extractor].append(r)

        n_extractors = len(ran.get((paper_id, reviewer)) or by_extractor)
        components, _ = align_groups(by_extractor, matcher, include_related=include_related)
        threshold = required_support(n_extractors, agreement)

        items: List[Dict[str, Any]] = []
        for component in components:
            members = [by_id[e] for e in component.error_ids if e in by_id]
            if not members:
                continue
            support = len({m.extractor for m in members})
            votes_error = sum(1 for m in members if m.is_error)
            is_error = votes_error * 2 >= len(members)

            stats.observe_item(
                n_extractors=n_extractors, support=support,
                split_vote=0 < votes_error < len(members),
                kept={
                    policy: support >= required_support(n_extractors, policy)
                    for policy in AGREEMENT_POLICIES
                },
                is_error=is_error,
            )
            if support < threshold:
                continue
            if errors_only and not is_error:
                continue
            best = max(members, key=lambda m: (m.confidence, len(m.description)))
            items.append({
                "reviewer": reviewer, "members": members, "best": best,
                "support": support, "is_error": is_error,
            })
        reviewer_items[reviewer] = items

    # ---- pass 2: across reviewers, align the surviving items --------------
    groups = {
        reviewer: [item["best"] for item in items]
        for reviewer, items in reviewer_items.items() if items
    }
    if not groups:
        return []

    item_by_best = {
        item["best"].error_id: item
        for items in reviewer_items.values() for item in items
    }
    components, _ = align_groups(groups, matcher, include_related=include_related)

    out: List[ReferenceError] = []
    for component in components:
        items = [item_by_best[e] for e in component.error_ids if e in item_by_best]
        if not items:
            continue
        lead = max(items, key=lambda it: (it["support"], it["best"].confidence))
        best = lead["best"]
        members = [m for item in items for m in item["members"]]
        out.append(ReferenceError(
            reference_id=f"ref_{best.error_id}",
            paper_id=paper_id,
            claim=best.claim,
            description=best.description,
            location=best.location,
            evidence=best.evidence,
            error_kind=best.error_kind,
            severity=_modal(m.severity for m in members),
            verifiability=_modal(m.verifiability for m in members),
            is_error=lead["is_error"],
            reviewers=sorted({item["reviewer"] for item in items}),
            extractors=sorted({m.extractor for m in members}),
            member_ids=[m.error_id for m in members],
            representative_id=best.error_id,
            extractor_support={item["reviewer"]: item["support"] for item in items},
            confidence=round(sum(m.confidence for m in members) / len(members), 4),
        ))
    return out


def _modal(values: Iterable[str]) -> str:
    """Most common non-empty value, ties broken by first occurrence."""
    counts: Dict[str, int] = defaultdict(int)
    order: List[str] = []
    for value in values:
        if not value:
            continue
        if value not in counts:
            order.append(value)
        counts[value] += 1
    if not counts:
        return ""
    return max(order, key=lambda v: counts[v])


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


class _Stats:
    """Extraction-reliability statistics gathered while building the reference."""

    def __init__(self, *, agreement: str):
        self.agreement = agreement
        self.n_items = 0
        self.n_split_votes = 0
        self.n_errors = 0
        self.support_rates: List[float] = []
        self.singleton_extractor = 0
        self.kept_by_policy: Dict[str, int] = {p: 0 for p in AGREEMENT_POLICIES}
        self.n_extractors_seen: Set[int] = set()

    def observe_item(
        self, *, n_extractors: int, support: int, split_vote: bool,
        kept: Dict[str, bool], is_error: bool,
    ) -> None:
        self.n_items += 1
        self.n_errors += int(is_error)
        self.n_split_votes += int(split_vote)
        self.n_extractors_seen.add(n_extractors)
        if n_extractors:
            self.support_rates.append(support / n_extractors)
        if support == 1:
            self.singleton_extractor += 1
        for policy, was_kept in kept.items():
            self.kept_by_policy[policy] += int(was_kept)

    def report(self, reference: List[ReferenceError]) -> Dict[str, Any]:
        n = self.n_items or 1
        multi = sum(1 for r in reference if r.n_reviewers > 1)
        n_ref = len(reference) or 1
        by_paper: Dict[str, int] = defaultdict(int)
        for r in reference:
            by_paper[r.paper_id] += 1

        return {
            "agreement_policy": self.agreement,
            "n_extractors_per_review": sorted(self.n_extractors_seen),
            # --- pass 1: do the mining models agree on what a reviewer said? --
            "extraction": {
                "n_candidate_items": self.n_items,
                "mean_extractor_support_rate": _round(
                    sum(self.support_rates) / len(self.support_rates)
                    if self.support_rates else None
                ),
                # Items only one model ever read out of the review: the size of
                # the transcription-noise problem this aggregation exists for.
                "single_extractor_rate": _round(self.singleton_extractor / n),
                "is_error_split_vote_rate": _round(self.n_split_votes / n),
                "n_kept_by_policy": dict(self.kept_by_policy),
            },
            # --- pass 2: the reference itself --------------------------------
            "reference": {
                "n_reference_errors": len(reference),
                "n_papers": len(by_paper),
                "mean_errors_per_paper": _round(
                    sum(by_paper.values()) / len(by_paper) if by_paper else None
                ),
                "mean_reviewers_per_error": _round(
                    sum(r.n_reviewers for r in reference) / n_ref
                ),
                # The E1 headline, now measured on de-duplicated reviewer
                # claims rather than on raw model output.
                "corroborated_rate": _round(multi / n_ref),
                "singleton_rate": _round((len(reference) - multi) / n_ref),
            },
        }


def _round(value: Optional[float]) -> Optional[float]:
    return round(value, 4) if isinstance(value, (int, float)) else None
