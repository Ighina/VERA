"""
The candidate universe: every error anyone proposed, with who proposed it.

Two discovery channels are pooled per paper (OPENAI_NEW_METRICS_PLAN §6):

    H  human reviewers, as transcribed by the mining models and aggregated
       into the reviewer reference (so a "human vote" is a reviewer, not a
       mining model — the mining models all read the *same* review and are
       therefore maximally dependent, which is exactly why they must be
       collapsed before they reach this layer);
    L  the blind LLM reviewers, which read the paper and never saw a review.

Pooling them gives, per candidate, a vote vector

    (k_H of n_H reviewers,  L1, L2, L3)

which is the sufficient statistic for everything downstream.  Note what the
vector is *not*: it is not six exchangeable annotators.  Reviewer identities are
paper-specific, so reviewers are modelled as one exchangeable class with a
shared detection rate, while each LLM is identifiable across papers and gets its
own.  Treating three reviewers as three named annotators would invent
parameters the data cannot separate.

Everything here is conditional on the matcher: a "candidate" exists because the
matcher merged some findings and not others.  At the default threshold the
matcher under-merges, which inflates the candidate count and depresses the
overlap between channels — so every estimate built on this file inherits the
threshold's sensitivity, and the estimation stage re-reports it.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from vera.wild.matching import Matcher, align_groups
from vera.wild.reference import ReferenceError
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)


@dataclass
class Candidate:
    """One putative error, with the votes of both discovery channels."""

    candidate_id: str
    paper_id: str
    claim: str = ""
    description: str = ""
    location: str = ""
    evidence: str = ""

    n_reviewers: int = 0          # reviewers of this paper (the denominator)
    k_reviewers: int = 0          # reviewers who reported this candidate
    reviewers: List[str] = field(default_factory=list)
    llm_votes: Dict[str, int] = field(default_factory=dict)   # model -> 0/1
    member_ids: List[str] = field(default_factory=list)
    representative_id: str = ""
    severity: str = ""

    @property
    def n_llm(self) -> int:
        return len(self.llm_votes)

    @property
    def k_llm(self) -> int:
        return sum(self.llm_votes.values())

    @property
    def pattern(self) -> str:
        """The stratum label: ``H<k>/L<k>``."""
        return f"H{self.k_reviewers}/L{self.k_llm}"

    @property
    def channel(self) -> str:
        if self.k_reviewers and self.k_llm:
            return "both"
        return "human_only" if self.k_reviewers else "llm_only"

    def to_dict(self) -> Dict[str, Any]:
        return {
            **asdict(self),
            "n_llm": self.n_llm, "k_llm": self.k_llm,
            "pattern": self.pattern, "channel": self.channel,
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Candidate":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in row.items() if k in known})


def build_candidates(
    reference: Sequence[ReferenceError],
    llm_records: Sequence[ErrorRecord],
    records_by_id: Dict[str, ErrorRecord],
    matcher: Matcher,
    *,
    papers: Optional[Sequence[str]] = None,
    include_related: bool = False,
    reviewers_by_paper: Optional[Dict[str, int]] = None,
) -> List[Candidate]:
    """Align the human reference and the blind-LLM findings into one universe."""
    wanted = set(papers) if papers is not None else None

    ref_by_paper: Dict[str, List[ReferenceError]] = defaultdict(list)
    for entry in reference:
        if entry.is_error and (wanted is None or entry.paper_id in wanted):
            ref_by_paper[entry.paper_id].append(entry)

    llm_by_paper: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for record in llm_records:
        if record.is_error and (wanted is None or record.paper_id in wanted):
            llm_by_paper[record.paper_id].append(record)

    all_models = sorted({r.extractor for r in llm_records if r.is_error})
    paper_ids = sorted(set(ref_by_paper) | set(llm_by_paper))
    out: List[Candidate] = []

    for paper_id in paper_ids:
        entries = ref_by_paper.get(paper_id, [])
        entry_by_record = {}
        groups: Dict[str, List[ErrorRecord]] = {}

        human_records: List[ErrorRecord] = []
        for entry in entries:
            record = records_by_id.get(entry.representative_id)
            if record is None:
                continue
            human_records.append(record)
            entry_by_record[record.error_id] = entry
        if human_records:
            groups["H"] = human_records

        for record in llm_by_paper.get(paper_id, []):
            groups.setdefault(f"L:{record.extractor}", []).append(record)
        if not groups:
            continue

        # Models that actually ran on this paper set the LLM denominator; a
        # model that never saw the paper must not count as a negative vote.
        models_here = sorted({r.extractor for r in llm_by_paper.get(paper_id, [])})
        models = models_here or all_models

        n_reviewers = (reviewers_by_paper or {}).get(paper_id) or len(
            {r for e in entries for r in e.reviewers}
        )

        components, _ = align_groups(groups, matcher, include_related=include_related)
        for component in components:
            members = [records_by_id[e] for e in component.error_ids if e in records_by_id]
            if not members:
                continue
            reviewers: List[str] = []
            severity = ""
            for member in members:
                entry = entry_by_record.get(member.error_id)
                if entry is not None:
                    reviewers = sorted(set(reviewers) | set(entry.reviewers))
                    severity = severity or entry.severity
            voted = {m.extractor for m in members if m.condition == "wild"}
            lead = max(members, key=lambda m: (bool(entry_by_record.get(m.error_id)),
                                               m.confidence))
            out.append(Candidate(
                candidate_id=f"cand_{lead.error_id}",
                paper_id=paper_id,
                claim=lead.claim, description=lead.description,
                location=lead.location, evidence=lead.evidence,
                n_reviewers=n_reviewers, k_reviewers=len(reviewers), reviewers=reviewers,
                llm_votes={m: int(m in voted) for m in models},
                member_ids=[m.error_id for m in members],
                representative_id=lead.error_id,
                severity=severity or lead.severity,
            ))

    logger.info(
        "Candidate universe: %d candidates over %d papers "
        "(%d human-only, %d LLM-only, %d both)",
        len(out), len(paper_ids),
        sum(1 for c in out if c.channel == "human_only"),
        sum(1 for c in out if c.channel == "llm_only"),
        sum(1 for c in out if c.channel == "both"),
    )
    return out


def pattern_table(candidates: Sequence[Candidate]) -> Dict[str, int]:
    """Counts per disagreement pattern — the strata for adjudication."""
    counts: Dict[str, int] = defaultdict(int)
    for candidate in candidates:
        counts[candidate.pattern] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
