"""
Alignment of free-text error sets, and the coverage metrics built on it.

Everything in E1/E2 of REVISED_PLAN.md reduces to one question — *are these two
reported errors the same error?* — so it is answered once, by a swappable
:class:`Matcher`, and every metric is then computed from the result:

- **embedding** — cosine similarity over ``claim + description``, greedy
  maximum-weight matching above a threshold;
- **llm** — a judge sees both sets and returns ``same`` / ``related`` pairs.

Reported errors are grouped into **streams** (one reviewer as read by one
extractor; one verifier model in one condition).  Aligning every pair of
streams within a paper and taking connected components over the ``same`` edges
yields the paper's **distinct errors**, each with the set of streams that
reported it.  All coverage, agreement and saturation numbers fall out of that
structure.

A caveat worth keeping in view when reading the numbers: connected components
are transitive and matching is not, so a chain of individually plausible links
can merge two genuinely different errors.  ``transitive_merge_rate`` in the
output reports how often components were formed by chains longer than one
edge, which is the rate at which this could be happening.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from vera.providers.base import BaseProvider
from vera.wild import prompts
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)


def stream_of(record: ErrorRecord) -> str:
    """The annotator stream a record belongs to.

    ``mine`` records are per (reviewer, extractor): reviewer R2 as read by two
    models is two streams, which is what lets model variance be separated from
    reviewer variance.
    """
    if record.condition == "mine":
        return f"mine:{record.extractor}:{record.source_id}"
    if record.variant:
        # Two benchmark arms of the same model are different annotators; a key
        # that ignored the arm would merge the systems being compared.
        return f"{record.condition}:{record.variant}:{record.extractor}"
    return f"{record.condition}:{record.extractor}"


# ---------------------------------------------------------------------------
# Matchers
# ---------------------------------------------------------------------------


@dataclass
class Pair:
    a_id: str
    b_id: str
    verdict: str          # same | related
    score: float = 0.0
    rationale: str = ""


class Matcher(ABC):
    name: str = "matcher"

    @abstractmethod
    def match(self, a: List[ErrorRecord], b: List[ErrorRecord]) -> List[Pair]:
        """Return pairs across two sets of records about the same paper."""


class EmbeddingMatcher(Matcher):
    """Greedy maximum-similarity matching over embedded error statements."""

    name = "embedding"

    def __init__(
        self,
        embedder,
        *,
        threshold: float = 0.72,
        related_threshold: float = 0.60,
        cache_dir: Optional[str] = None,
    ):
        self._embedder = embedder
        self.threshold = threshold
        self.related_threshold = related_threshold
        self._cache_dir = cache_dir
        self._vectors: Dict[str, Any] = {}

    def prefit(self, records: Sequence[ErrorRecord]) -> None:
        """Embed every record once, up front.

        Worth doing: matching is O(streams²) per paper, and without this the
        same record would be re-embedded once per pairing.
        """
        pending = [r for r in records if r.error_id not in self._vectors]
        if not pending:
            return
        vectors = self._embedder.encode_cached([r.text for r in pending], self._cache_dir)
        for record, vector in zip(pending, vectors):
            self._vectors[record.error_id] = vector

    def _matrix(self, a: List[ErrorRecord], b: List[ErrorRecord]):
        import numpy as np

        self.prefit([*a, *b])
        va = np.vstack([self._vectors[r.error_id] for r in a])
        vb = np.vstack([self._vectors[r.error_id] for r in b])
        return va @ vb.T  # both sides are L2-normalised => cosine similarity

    def match(self, a: List[ErrorRecord], b: List[ErrorRecord]) -> List[Pair]:
        if not a or not b:
            return []
        sims = self._matrix(a, b)

        candidates: List[Tuple[float, int, int]] = [
            (float(sims[i, j]), i, j)
            for i in range(len(a))
            for j in range(len(b))
            if sims[i, j] >= self.related_threshold
        ]
        candidates.sort(reverse=True)

        used_a: Set[int] = set()
        used_b: Set[int] = set()
        pairs: List[Pair] = []
        for score, i, j in candidates:
            if i in used_a or j in used_b:
                continue
            used_a.add(i)
            used_b.add(j)
            pairs.append(Pair(
                a_id=a[i].error_id,
                b_id=b[j].error_id,
                verdict="same" if score >= self.threshold else "related",
                score=round(score, 4),
            ))
        return pairs


class LLMMatcher(Matcher):
    """Alignment by an LLM judge.

    Responses are cached on disk by the exact pair of item sets being compared,
    because unlike the embedding matcher every call here costs money: a rerun,
    a crash halfway through a corpus, or a second scoring pass with different
    thresholds must not re-buy judgements already made.
    """

    name = "llm"

    def __init__(self, provider: BaseProvider, *, cache_dir: Optional[str] = None):
        self._provider = provider
        self._system = prompts.build_matching_system_prompt()
        self._cache_dir = Path(cache_dir) / "llm_matcher" if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._hits = 0
        self._misses = 0

    def _cache_path(self, user_prompt: str) -> Optional[Path]:
        if not self._cache_dir:
            return None
        key = hashlib.sha256(
            (self._provider.name + "||" + self._system + "||" + user_prompt).encode("utf-8")
        ).hexdigest()[:32]
        return self._cache_dir / f"{key}.json"

    def match(self, a: List[ErrorRecord], b: List[ErrorRecord]) -> List[Pair]:
        if not a or not b:
            return []
        by_id = {r.error_id: r for r in [*a, *b]}
        user_prompt = prompts.build_matching_user_prompt(
            prompts.render_items(a), prompts.render_items(b)
        )

        cache_path = self._cache_path(user_prompt)
        raw = ""
        if cache_path is not None and cache_path.is_file():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))["raw"]
                self._hits += 1
            except (json.JSONDecodeError, KeyError, OSError):
                cache_path.unlink(missing_ok=True)
                raw = ""

        if not raw:
            raw = self._provider.complete(
                self._system, user_prompt, context=f"match {a[0].paper_id}",
            )
            self._misses += 1
            if cache_path is not None and raw:
                cache_path.write_text(
                    json.dumps({"paper_id": a[0].paper_id, "raw": raw}, ensure_ascii=False),
                    encoding="utf-8",
                )
            if (self._hits + self._misses) % 50 == 0:
                logger.info("LLM matcher: %d call(s), %d served from cache",
                            self._misses, self._hits)
        pairs: List[Pair] = []
        used_a: Set[str] = set()
        used_b: Set[str] = set()
        for p in prompts.parse_pairs(raw):
            if p["a_id"] not in by_id or p["b_id"] not in by_id:
                continue
            # Enforce the one-counterpart rule the prompt states, in case the
            # judge did not.
            if p["verdict"] == "same":
                if p["a_id"] in used_a or p["b_id"] in used_b:
                    continue
                used_a.add(p["a_id"])
                used_b.add(p["b_id"])
            pairs.append(Pair(
                a_id=p["a_id"], b_id=p["b_id"], verdict=p["verdict"],
                score=p["confidence"], rationale=p["rationale"],
            ))
        return pairs


# ---------------------------------------------------------------------------
# Components: the distinct errors of a paper
# ---------------------------------------------------------------------------


@dataclass
class Component:
    """One distinct error of a paper, as reported by one or more streams."""

    paper_id: str
    error_ids: List[str] = field(default_factory=list)
    streams: Set[str] = field(default_factory=set)
    conditions: Set[str] = field(default_factory=set)
    extractors: Set[str] = field(default_factory=set)
    reviewers: Set[str] = field(default_factory=set)
    representative: str = ""
    chained: bool = False   # formed via >1 edge (see module docstring)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paper_id": self.paper_id,
            "error_ids": self.error_ids,
            "streams": sorted(self.streams),
            "conditions": sorted(self.conditions),
            "extractors": sorted(self.extractors),
            "reviewers": sorted(self.reviewers),
            "representative": self.representative,
            "n_mentions": len(self.error_ids),
            "chained": self.chained,
        }


class _UnionFind:
    def __init__(self, items: Iterable[str]):
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x: str, y: str) -> bool:
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        self.parent[ry] = rx
        return True


def align_paper(
    records: List[ErrorRecord],
    matcher: Matcher,
    *,
    include_related: bool = False,
) -> Tuple[List[Component], List[Pair]]:
    """Align all streams of one paper and return its distinct errors."""
    by_stream: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        by_stream[stream_of(r)].append(r)
    return align_groups(by_stream, matcher, include_related=include_related)


def align_groups(
    groups: Dict[str, List[ErrorRecord]],
    matcher: Matcher,
    *,
    include_related: bool = False,
) -> Tuple[List[Component], List[Pair]]:
    """Align records grouped by an arbitrary key, within one paper.

    Factored out of :func:`align_paper` because the reference builder aligns the
    same records twice under different groupings — first by extractor (do the
    mining models agree on what one reviewer said?), then by reviewer (do two
    reviewers report the same error?).  Which grouping is in force is exactly
    what distinguishes the two questions, so it has to be a parameter.
    """
    records = [r for rs in groups.values() for r in rs]
    if not records:
        return [], []

    paper_id = records[0].paper_id
    by_stream = groups

    all_pairs: List[Pair] = []
    for s1, s2 in itertools.combinations(sorted(by_stream), 2):
        all_pairs.extend(matcher.match(by_stream[s1], by_stream[s2]))

    accepted = {"same", "related"} if include_related else {"same"}
    by_id = {r.error_id: r for r in records}
    uf = _UnionFind(by_id)
    merges: Dict[str, int] = defaultdict(int)
    for p in all_pairs:
        if p.verdict in accepted and uf.union(p.a_id, p.b_id):
            merges[uf.find(p.a_id)] += 1

    grouped: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for error_id, record in by_id.items():
        grouped[uf.find(error_id)].append(record)

    # `streams` reports the grouping that was actually aligned over, which is
    # the caller's key — not always stream_of().
    key_of = {r.error_id: key for key, rs in by_stream.items() for r in rs}

    components: List[Component] = []
    for root, members in grouped.items():
        best = max(members, key=lambda r: r.confidence)
        components.append(Component(
            paper_id=paper_id,
            error_ids=[m.error_id for m in members],
            streams={key_of[m.error_id] for m in members},
            conditions={m.condition for m in members},
            extractors={m.extractor for m in members},
            reviewers={m.source_id for m in members if m.condition == "mine"},
            representative=best.claim,
            chained=merges.get(root, 0) > 1,
        ))
    return components, all_pairs


def align_corpus(
    records: List[ErrorRecord],
    matcher: Matcher,
    *,
    include_related: bool = False,
    errors_only: bool = True,
) -> Tuple[List[Component], List[Pair]]:
    """Align every paper independently (errors from different papers never match)."""
    if errors_only:
        records = [r for r in records if r.is_error]
    if isinstance(matcher, EmbeddingMatcher):
        matcher.prefit(records)

    by_paper: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        by_paper[r.paper_id].append(r)

    components: List[Component] = []
    pairs: List[Pair] = []
    for i, (paper_id, paper_records) in enumerate(sorted(by_paper.items()), 1):
        c, p = align_paper(paper_records, matcher, include_related=include_related)
        components.extend(c)
        pairs.extend(p)
        if i % 25 == 0:
            logger.info("Aligned %d/%d papers", i, len(by_paper))

    logger.info(
        "Alignment complete: %d mentions -> %d distinct errors over %d papers",
        len(records), len(components), len(by_paper),
    )
    return components, pairs


# ---------------------------------------------------------------------------
# Coverage metrics (E1, E2)
# ---------------------------------------------------------------------------


def _mean(values: Sequence[float]) -> Optional[float]:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def pairwise_stream_agreement(
    components: List[Component], *, streams_filter=None
) -> Dict[str, Any]:
    """Pairwise coverage and Jaccard between streams, within each paper.

    ``coverage(S1->S2)`` is the share of S1's errors that S2 also reported.
    Reported as a mean over papers, so a paper with many errors does not
    dominate.
    """
    by_paper: Dict[str, List[Component]] = defaultdict(list)
    for c in components:
        by_paper[c.paper_id].append(c)

    per_pair: Dict[Tuple[str, str], List[Tuple[float, float]]] = defaultdict(list)
    jaccards: List[float] = []
    coverages: List[float] = []

    for paper_id, comps in by_paper.items():
        streams: Set[str] = set()
        for c in comps:
            streams |= {s for s in c.streams if streams_filter is None or streams_filter(s)}
        for s1, s2 in itertools.combinations(sorted(streams), 2):
            n1 = sum(1 for c in comps if s1 in c.streams)
            n2 = sum(1 for c in comps if s2 in c.streams)
            both = sum(1 for c in comps if s1 in c.streams and s2 in c.streams)
            if not n1 or not n2:
                continue
            jaccard = both / (n1 + n2 - both)
            per_pair[(s1, s2)].append((both / n1, both / n2))
            jaccards.append(jaccard)
            coverages.extend([both / n1, both / n2])

    return {
        "mean_jaccard": _mean(jaccards),
        "mean_coverage": _mean(coverages),
        "n_stream_pairs_observed": len(jaccards),
        "per_stream_pair": {
            f"{s1}|{s2}": {
                "n_papers": len(values),
                "mean_coverage_a_to_b": _mean([v[0] for v in values]),
                "mean_coverage_b_to_a": _mean([v[1] for v in values]),
            }
            for (s1, s2), values in sorted(per_pair.items())
        },
    }


def reviewer_coverage(components: List[Component]) -> Dict[str, Any]:
    """E1: how much do reviewers agree on errors?

    Computed per extractor so that model variance and reviewer variance are not
    confounded: ``per_extractor`` holds reviewer-vs-reviewer agreement as seen
    through one mining model at a time.
    """
    extractors = sorted({
        s.split(":")[1] for c in components for s in c.streams if s.startswith("mine:")
    })

    per_extractor: Dict[str, Any] = {}
    for extractor in extractors:
        per_extractor[extractor] = pairwise_stream_agreement(
            components, streams_filter=lambda s, e=extractor: s.startswith(f"mine:{e}:")
        )

    mine_components = [c for c in components if "mine" in c.conditions]
    per_paper_reviewers: Dict[str, Set[str]] = defaultdict(set)
    for c in mine_components:
        per_paper_reviewers[c.paper_id] |= c.reviewers

    singleton = sum(1 for c in mine_components if len(c.reviewers) == 1)
    multi = sum(1 for c in mine_components if len(c.reviewers) > 1)

    return {
        "n_distinct_errors": len(mine_components),
        "n_papers": len(per_paper_reviewers),
        "mean_reviewers_per_paper": _mean([len(v) for v in per_paper_reviewers.values()]),
        "mean_distinct_errors_per_paper": _mean([
            sum(1 for c in mine_components if c.paper_id == p) for p in per_paper_reviewers
        ]),
        # The headline of E1: if most errors are reported by exactly one
        # reviewer, no single review can serve as ground truth.
        "singleton_rate": round(singleton / len(mine_components), 4) if mine_components else None,
        "corroborated_rate": round(multi / len(mine_components), 4) if mine_components else None,
        "per_extractor": per_extractor,
        "saturation": reviewer_saturation(mine_components),
    }


def reviewer_saturation(
    components: List[Component], *, max_reviewers: int = 6, n_permutations: int = 50
) -> Dict[str, Any]:
    """Distinct errors recovered by the first k reviewers, averaged over orderings.

    A flattening curve means extra reviewers stop adding errors; a curve that
    keeps climbing means the review pool is nowhere near exhaustive, and any
    "recall against reviewers" number is an underestimate of the true error set.
    """
    import random

    by_paper: Dict[str, List[Component]] = defaultdict(list)
    for c in components:
        by_paper[c.paper_id].append(c)

    curve: Dict[int, List[float]] = defaultdict(list)
    rng = random.Random(0)
    for paper_id, comps in by_paper.items():
        reviewers = sorted({r for c in comps for r in c.reviewers})
        if len(reviewers) < 2:
            continue
        for _ in range(n_permutations):
            order = reviewers[:]
            rng.shuffle(order)
            seen: Set[int] = set()
            for k, reviewer in enumerate(order[:max_reviewers], start=1):
                for i, c in enumerate(comps):
                    if reviewer in c.reviewers:
                        seen.add(i)
                curve[k].append(len(seen))

    return {
        "mean_distinct_errors_after_k_reviewers": {
            str(k): _mean(values) for k, values in sorted(curve.items())
        },
        "n_permutations": n_permutations,
    }


def condition_coverage(components: List[Component]) -> Dict[str, Any]:
    """E2: what do the LLM conditions recover, and what do they add?

    ``recall_vs_reviewers`` is the share of reviewer-reported errors that a
    condition also found.  It is *not* recall against truth: the reviewer pool
    is itself incomplete (see :func:`reviewer_saturation`) and partly wrong
    (see the precision study), so it is reported as coverage of a weak
    reference and discounted by measured precision before any claim is made.
    """
    mine_components = [c for c in components if "mine" in c.conditions]
    out: Dict[str, Any] = {
        "n_distinct_errors_total": len(components),
        "n_reviewer_reported": len(mine_components),
        "per_condition": {},
    }

    for condition in ("wild", "guided"):
        found = [c for c in components if condition in c.conditions]
        if not found:
            continue
        overlap = sum(1 for c in mine_components if condition in c.conditions)
        novel = [c for c in found if "mine" not in c.conditions]
        out["per_condition"][condition] = {
            "n_distinct_errors": len(found),
            "recall_vs_reviewers": (
                round(overlap / len(mine_components), 4) if mine_components else None
            ),
            "precision_vs_reviewers": round(overlap / len(found), 4),
            "n_novel": len(novel),
            "novel_rate": round(len(novel) / len(found), 4),
            "model_agreement": pairwise_stream_agreement(
                components, streams_filter=lambda s, c=condition: s.startswith(f"{c}:")
            ),
        }

    n_wild = sum(1 for c in components if "wild" in c.conditions)
    n_guided = sum(1 for c in components if "guided" in c.conditions)
    if n_wild and n_guided:
        both = sum(
            1 for c in components if "wild" in c.conditions and "guided" in c.conditions
        )
        out["wild_vs_guided"] = {
            "n_wild_only": n_wild - both,
            "n_guided_only": n_guided - both,
            "n_both": both,
            "jaccard": round(both / (n_wild + n_guided - both), 4),
        }
    return out


def coverage_report(
    components: List[Component],
    records: List[ErrorRecord],
    *,
    matcher_name: str = "",
) -> Dict[str, Any]:
    """The full E1 + E2 report over an aligned corpus."""
    chained = sum(1 for c in components if c.chained)
    by_condition: Dict[str, int] = defaultdict(int)
    non_errors: Dict[str, int] = defaultdict(int)
    objection_kinds: Dict[str, int] = defaultdict(int)
    for r in records:
        if r.is_error:
            by_condition[r.condition] += 1
        else:
            non_errors[r.condition] += 1
            objection_kinds[r.objection_kind or "unspecified"] += 1

    total_mined = by_condition["mine"] + non_errors["mine"]
    return {
        "matcher": matcher_name,
        "n_records": len(records),
        "n_error_records_by_condition": dict(by_condition),
        "n_non_error_records_by_condition": dict(non_errors),
        # The error/non-error split in reviews is a finding in its own right:
        # it quantifies how much of peer review is about correctness at all.
        "review_error_share": (
            round(by_condition["mine"] / total_mined, 4) if total_mined else None
        ),
        "objection_kinds": dict(sorted(objection_kinds.items(), key=lambda kv: -kv[1])),
        "transitive_merge_rate": (
            round(chained / len(components), 4) if components else None
        ),
        "reviewer_coverage": reviewer_coverage(components),
        "condition_coverage": condition_coverage(components),
    }


def build_matcher(
    kind: str,
    *,
    provider: Optional[BaseProvider] = None,
    embedder=None,
    threshold: float = 0.72,
    related_threshold: float = 0.60,
    cache_dir: Optional[str] = None,
) -> Matcher:
    if kind == "embedding":
        if embedder is None:
            from vera.cluster.embeddings import get_embedder

            embedder = get_embedder("auto")
        return EmbeddingMatcher(
            embedder,
            threshold=threshold,
            related_threshold=related_threshold,
            cache_dir=cache_dir,
        )
    if kind == "llm":
        if provider is None:
            raise ValueError("the llm matcher needs a provider")
        return LLMMatcher(provider, cache_dir=cache_dir)
    raise ValueError(f"Unknown matcher '{kind}'. Known: embedding, llm")
