"""
Scoring LLM verifiers against the reviewer reference.

The reference (:mod:`vera.wild.reference`) is the aggregated ``mine`` dataset:
one entry per distinct error the reviewers reported, de-duplicated across the
mining models and across reviewers.  This module asks, of every verification
stream — one model in one condition (``wild`` = no taxonomy, ``guided`` =
taxonomy-guided, ``audit``) — how much of it that stream recovered, and what it
reported that no reviewer did.

Three deliberate choices, because each is a way this measurement usually goes
wrong:

1. **Matching is bipartite, stream against reference.**  The corpus-wide
   union-find in :func:`vera.wild.matching.align_corpus` lets a verifier's
   finding chain two distinct reviewer errors into one component; here each
   stream is matched against the reference and nothing else, so a stream can
   never alter the reference it is being scored against.

2. **Unmatched findings are `novel`, never `false positive`.**  The reviewer
   pool is incomplete (see the saturation curve) — a finding no reviewer made
   may be a genuine error nobody caught.  Only the human precision study can
   split novel into correct and wrong, and until it has, calling these errors
   would silently convert "reviewers missed it" into "the model was wrong".

3. **Humans and models are compared leave-one-reviewer-out.**  Scoring a
   reviewer against a reference they helped build guarantees them a head start.
   So for each reviewer r, the target is the reference restricted to errors
   *other* reviewers reported, and both r and every LLM stream are scored
   against that same target.  ``leave_one_out`` is the only human-vs-LLM
   comparison here that is like for like.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from vera.wild.matching import Matcher
from vera.wild.reference import ReferenceError
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

VERIFICATION_CONDITIONS = ("wild", "guided", "audit")


def stream_key(record: ErrorRecord) -> str:
    return f"{record.condition}:{record.extractor}"


# ---------------------------------------------------------------------------
# Matching a stream against the reference
# ---------------------------------------------------------------------------


def match_findings(
    findings: List[ErrorRecord],
    targets: List[ErrorRecord],
    matcher: Matcher,
    *,
    include_related: bool,
) -> Dict[str, str]:
    """``finding error_id -> matched target error_id`` for one paper."""
    if not findings or not targets:
        return {}
    accepted = {"same", "related"} if include_related else {"same"}
    target_ids = {t.error_id for t in targets}
    finding_ids = {f.error_id for f in findings}

    matched: Dict[str, str] = {}
    used_targets: Set[str] = set()
    for pair in matcher.match(findings, targets):
        if pair.verdict not in accepted:
            continue
        # The matcher is called (findings, targets), but an LLM judge may echo
        # the ids back in either order; normalise rather than trust it.
        a, b = pair.a_id, pair.b_id
        if a in target_ids and b in finding_ids:
            a, b = b, a
        if a not in finding_ids or b not in target_ids:
            continue
        if a in matched or b in used_targets:
            continue
        matched[a] = b
        used_targets.add(b)
    return matched


def _score(
    *,
    n_targets: int,
    n_findings: int,
    n_matched_targets: int,
    n_matched_findings: int,
) -> Dict[str, Any]:
    return {
        "n_reference": n_targets,
        "n_findings": n_findings,
        "n_matched_reference": n_matched_targets,
        "n_novel": n_findings - n_matched_findings,
        "recall": _ratio(n_matched_targets, n_targets),
        "match_rate": _ratio(n_matched_findings, n_findings),
        "novel_rate": _ratio(n_findings - n_matched_findings, n_findings),
    }


def _ratio(num: int, den: int) -> Optional[float]:
    return round(num / den, 4) if den else None


def _macro(values: Sequence[Optional[float]]) -> Optional[float]:
    real = [v for v in values if v is not None]
    return round(sum(real) / len(real), 4) if real else None


# ---------------------------------------------------------------------------
# The evaluation
# ---------------------------------------------------------------------------


def evaluate(
    reference: List[ReferenceError],
    records: Sequence[ErrorRecord],
    matcher: Matcher,
    *,
    include_related: bool = False,
    conditions: Sequence[str] = VERIFICATION_CONDITIONS,
    mine_records: Optional[Sequence[ErrorRecord]] = None,
) -> Dict[str, Any]:
    """Score every verification stream against *reference*.

    ``mine_records`` are the raw mined records; they are needed only to place a
    reviewer's own reports for the leave-one-out human baseline.
    """
    ref_by_paper: Dict[str, List[ReferenceError]] = defaultdict(list)
    for entry in reference:
        if entry.is_error:
            ref_by_paper[entry.paper_id].append(entry)
    if not ref_by_paper:
        return {"error": "the reference is empty — run the 'reference' stage first"}

    by_id = {r.error_id: r for r in records}
    for r in mine_records or []:
        by_id.setdefault(r.error_id, r)

    # The reference's representative records are what findings are matched to.
    targets_by_paper: Dict[str, List[ErrorRecord]] = {}
    entry_by_target: Dict[str, ReferenceError] = {}
    for paper_id, entries in ref_by_paper.items():
        targets: List[ErrorRecord] = []
        for entry in entries:
            record = by_id.get(entry.representative_id)
            if record is None:
                logger.debug("%s: representative %s missing", paper_id, entry.representative_id)
                continue
            targets.append(record)
            entry_by_target[record.error_id] = entry
        targets_by_paper[paper_id] = targets

    streams: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        if r.condition in conditions and r.is_error:
            streams[stream_key(r)].append(r)
    if not streams:
        return {"error": f"no records in conditions {list(conditions)} — run 'verify' first"}

    logger.info(
        "Evaluating %d stream(s) against %d reference error(s) over %d papers",
        len(streams), sum(len(v) for v in ref_by_paper.values()), len(ref_by_paper),
    )

    # matched[stream][paper] = {finding_id: target_id}
    matched: Dict[str, Dict[str, Dict[str, str]]] = defaultdict(dict)
    per_stream: Dict[str, Any] = {}
    for name, stream_records in sorted(streams.items()):
        by_paper: Dict[str, List[ErrorRecord]] = defaultdict(list)
        for r in stream_records:
            by_paper[r.paper_id].append(r)

        micro = {"targets": 0, "findings": 0, "hit_targets": 0, "hit_findings": 0}
        per_paper_recall: List[Optional[float]] = []
        per_paper_novel: List[Optional[float]] = []
        for paper_id, targets in targets_by_paper.items():
            findings = by_paper.get(paper_id, [])
            hits = match_findings(findings, targets, matcher, include_related=include_related)
            matched[name][paper_id] = hits

            micro["targets"] += len(targets)
            micro["findings"] += len(findings)
            micro["hit_targets"] += len(set(hits.values()))
            micro["hit_findings"] += len(hits)
            if targets:
                per_paper_recall.append(_ratio(len(set(hits.values())), len(targets)))
            if findings:
                per_paper_novel.append(_ratio(len(findings) - len(hits), len(findings)))

        entry = _score(
            n_targets=micro["targets"], n_findings=micro["findings"],
            n_matched_targets=micro["hit_targets"], n_matched_findings=micro["hit_findings"],
        )
        entry["macro_recall"] = _macro(per_paper_recall)
        entry["macro_novel_rate"] = _macro(per_paper_novel)
        entry["n_papers_with_findings"] = len(by_paper)
        entry["by_reference_support"] = _by_support(
            targets_by_paper, entry_by_target, matched[name]
        )
        entry["by_reference_severity"] = _by_severity(
            targets_by_paper, entry_by_target, matched[name]
        )
        entry["by_module"] = _by_module(streams[name], matched[name])
        per_stream[name] = entry

    return {
        "matcher": matcher.name,
        "include_related": include_related,
        "n_reference_errors": sum(len(v) for v in ref_by_paper.values()),
        "n_papers": len(ref_by_paper),
        "per_stream": per_stream,
        "pooled": _pooled(targets_by_paper, matched, streams),
        "leave_one_out": leave_one_out(
            reference, matched, stream_names=sorted(streams),
        ),
    }


# ---------------------------------------------------------------------------
# Breakdowns
# ---------------------------------------------------------------------------


def _bucketed(
    targets_by_paper: Dict[str, List[ErrorRecord]],
    entry_by_target: Dict[str, ReferenceError],
    matched_by_paper: Dict[str, Dict[str, str]],
    key,
) -> Dict[str, Any]:
    totals: Dict[str, int] = defaultdict(int)
    hits: Dict[str, int] = defaultdict(int)
    for paper_id, targets in targets_by_paper.items():
        found = set(matched_by_paper.get(paper_id, {}).values())
        for target in targets:
            entry = entry_by_target.get(target.error_id)
            if entry is None:
                continue
            bucket = key(entry)
            totals[bucket] += 1
            hits[bucket] += int(target.error_id in found)
    return {
        bucket: {"n": totals[bucket], "recall": _ratio(hits[bucket], totals[bucket])}
        for bucket in sorted(totals)
    }


def _by_support(targets_by_paper, entry_by_target, matched_by_paper) -> Dict[str, Any]:
    """Recall split by how many reviewers reported the error.

    An error two reviewers independently reported is better evidenced than one
    a single reviewer mentioned; a verifier that only recovers the corroborated
    ones is a different instrument from one that recovers both.
    """
    return _bucketed(
        targets_by_paper, entry_by_target, matched_by_paper,
        lambda e: "1_reviewer" if e.n_reviewers <= 1 else f"{min(e.n_reviewers, 3)}+_reviewers",
    )


def _by_severity(targets_by_paper, entry_by_target, matched_by_paper) -> Dict[str, Any]:
    return _bucketed(
        targets_by_paper, entry_by_target, matched_by_paper,
        lambda e: e.severity or "unstated",
    )


def _by_module(records: List[ErrorRecord], matched_by_paper: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    """For taxonomy-guided streams: which modules produced matches vs novelty."""
    if not any(r.module_id for r in records):
        return {}
    totals: Dict[str, int] = defaultdict(int)
    hits: Dict[str, int] = defaultdict(int)
    for r in records:
        module = r.module_id or "unset"
        totals[module] += 1
        hits[module] += int(r.error_id in matched_by_paper.get(r.paper_id, {}))
    return {
        module: {
            "n_findings": totals[module],
            "n_matching_reference": hits[module],
            "match_rate": _ratio(hits[module], totals[module]),
        }
        for module in sorted(totals)
    }


def _pooled(
    targets_by_paper: Dict[str, List[ErrorRecord]],
    matched: Dict[str, Dict[str, Dict[str, str]]],
    streams: Dict[str, List[ErrorRecord]],
) -> Dict[str, Any]:
    """What an ensemble of models recovers, per condition and overall.

    The gap between the best single model and the pooled number is the value of
    running several: if it is large, no single verifier can stand in for the set.
    """
    out: Dict[str, Any] = {}
    conditions = sorted({name.split(":", 1)[0] for name in streams})
    for condition in conditions + ["any_condition"]:
        names = [
            n for n in streams
            if condition == "any_condition" or n.split(":", 1)[0] == condition
        ]
        if len(names) < 1:
            continue
        n_targets = 0
        n_hit = 0
        for paper_id, targets in targets_by_paper.items():
            found: Set[str] = set()
            for name in names:
                found |= set(matched[name].get(paper_id, {}).values())
            n_targets += len(targets)
            n_hit += len(found)
        out[condition] = {
            "n_streams": len(names),
            "streams": sorted(names),
            "n_reference": n_targets,
            "n_matched_reference": n_hit,
            "pooled_recall": _ratio(n_hit, n_targets),
        }
    return out


# ---------------------------------------------------------------------------
# Human vs LLM, like for like
# ---------------------------------------------------------------------------


def leave_one_out(
    reference: List[ReferenceError],
    matched: Dict[str, Dict[str, Dict[str, str]]],
    *,
    stream_names: Sequence[str],
) -> Dict[str, Any]:
    """Reviewer-vs-model recall against the same held-out target set.

    For each (paper, reviewer r) the target is the reference errors that some
    reviewer *other than* r reported.  The human score is the share of that
    target r also reported — which the reference already records, since
    aligning reviewers is exactly what pass 2 of the reference build did, so no
    further matching is needed.  The model score is the share of the same
    target that stream matched.

    Model hits are read off the full-reference matching rather than re-matched
    per fold.  Re-running a bipartite match on each subset could shuffle which
    target a finding is assigned to, but only among targets it already matched;
    the saving is a factor of #reviewers in judge calls, which for the LLM
    matcher is the difference between a run and a bill.
    """
    ref_by_paper: Dict[str, List[ReferenceError]] = defaultdict(list)
    for entry in reference:
        if entry.is_error:
            ref_by_paper[entry.paper_id].append(entry)

    human: List[Optional[float]] = []
    model: Dict[str, List[Optional[float]]] = defaultdict(list)
    n_folds = 0
    n_papers = 0

    for paper_id, entries in ref_by_paper.items():
        reviewers = sorted({r for e in entries for r in e.reviewers})
        if len(reviewers) < 2:
            continue  # with one reviewer there is nothing to hold out
        n_papers += 1
        for reviewer in reviewers:
            held_out = [e for e in entries if any(x != reviewer for x in e.reviewers)]
            if not held_out:
                continue
            n_folds += 1

            hits = sum(1 for e in held_out if reviewer in e.reviewers)
            human.append(_ratio(hits, len(held_out)))

            for name in stream_names:
                found = set(matched.get(name, {}).get(paper_id, {}).values())
                model[name].append(_ratio(
                    sum(1 for e in held_out if e.representative_id in found),
                    len(held_out),
                ))

    if not n_folds:
        return {"note": "no paper has two or more reviewers in the reference"}

    return {
        "n_folds": n_folds,
        "n_papers": n_papers,
        "description": (
            "For each (paper, reviewer), the target is the reference errors "
            "reported by the OTHER reviewers. Recall is averaged over folds."
        ),
        "human_reviewer_recall": _macro(human),
        "model_recall": {name: _macro(values) for name, values in sorted(model.items())},
    }


# ---------------------------------------------------------------------------
# Markdown summary
# ---------------------------------------------------------------------------


def render_markdown(report: Dict[str, Any], reference_report: Dict[str, Any]) -> str:
    """A readable summary of the evaluation."""
    if "error" in report:
        return f"# Evaluation\n\n**{report['error']}**\n"

    lines = [
        "# LLM verifiers vs. the reviewer reference",
        "",
        f"- Reference: **{report['n_reference_errors']} distinct reviewer-reported "
        f"errors** over {report['n_papers']} papers",
        f"- Matcher: `{report['matcher']}`"
        + (" (related pairs count as matches)" if report["include_related"] else ""),
    ]
    extraction = (reference_report or {}).get("extraction", {})
    ref_stats = (reference_report or {}).get("reference", {})
    if extraction:
        lines += [
            f"- Aggregation: `{reference_report.get('agreement_policy')}` across "
            f"mining models; mean extractor support "
            f"{extraction.get('mean_extractor_support_rate')}, "
            f"{extraction.get('single_extractor_rate')} of candidate items were "
            f"read by only one model",
            f"- Reviewer corroboration: {ref_stats.get('corroborated_rate')} of "
            f"reference errors were reported by more than one reviewer",
        ]
    lines += ["", "## Per stream", "",
              "| Stream | Recall | Macro recall | Findings | Matched | Novel | Novel rate |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, s in sorted(
        report["per_stream"].items(), key=lambda kv: -(kv[1]["recall"] or 0)
    ):
        lines.append(
            f"| `{name}` | {_fmt(s['recall'])} | {_fmt(s['macro_recall'])} "
            f"| {s['n_findings']} | {s['n_matched_reference']} | {s['n_novel']} "
            f"| {_fmt(s['novel_rate'])} |"
        )

    lines += ["", "## Pooled (ensembles)", "",
              "| Condition | Streams | Pooled recall |", "| --- | ---: | ---: |"]
    for condition, p in report["pooled"].items():
        lines.append(f"| `{condition}` | {p['n_streams']} | {_fmt(p['pooled_recall'])} |")

    loo = report.get("leave_one_out") or {}
    if loo.get("n_folds"):
        lines += [
            "", "## Human vs. model, leave-one-reviewer-out", "",
            loo["description"], "",
            f"Folds: {loo['n_folds']}", "",
            "| Who | Recall of the other reviewers' errors |", "| --- | ---: |",
            f"| **human reviewer** | {_fmt(loo['human_reviewer_recall'])} |",
        ]
        for name, value in sorted(
            loo["model_recall"].items(), key=lambda kv: -(kv[1] or 0)
        ):
            lines.append(f"| `{name}` | {_fmt(value)} |")

    lines += [
        "", "## Reading these numbers", "",
        "- `recall` is coverage of a **weak reference**: reviewers miss errors "
        "(see the saturation curve) and are sometimes wrong, so it is not "
        "recall against truth.",
        "- `novel` findings are *unmatched*, not *false*. Splitting them into "
        "correct and incorrect is what the human precision study does.",
        "- The leave-one-out table is the only strictly like-for-like "
        "human/model comparison here: both sides are scored against the same "
        "held-out reviewers' errors.",
        "",
    ]
    return "\n".join(lines)


def _fmt(value: Optional[float]) -> str:
    return f"{value:.3f}" if isinstance(value, float) else "—"
