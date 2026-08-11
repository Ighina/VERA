"""
Scoring the benchmark arms (PAPER_PLAN §4 and §5.2).

Two modes, because the paper needs both before and after the manual
verification pass exists:

``reference``  score against the mined reviewer reference restricted to the
               test papers.  Gives recall of what reviewers reported and the
               novelty rate.  Available now; a *weak* reference, so unmatched
               findings are `novel`, never `false positive`.

``gold``       score against the manually verified test set.  Gold is treated
               as exhaustive for its papers, so a finding that matches nothing
               is a false positive and a gold error nothing matched is a false
               negative, giving Precision, Recall and F1 as the plan specifies.

Confidence intervals are a **cluster bootstrap over papers**, not over
individual predictions: findings within one paper are strongly correlated
(a model that misreads a paper misreads it repeatedly), so resampling
predictions independently would understate the variance considerably.  Papers
are the independent unit, and resampling them costs no API calls.

Arms are compared to the proposed arm with a **paired** bootstrap — the same
resampled paper sets for both arms — which removes the between-paper variance
that both arms share and is what makes a difference of a few points testable at
this corpus size.
"""

from __future__ import annotations

import logging
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from vera.wild.evaluate import match_findings
from vera.wild.matching import Matcher
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

PROPOSED_ARM = "induced"


@dataclass
class PaperCounts:
    """Per-paper sufficient statistics; every metric is a ratio of their sums."""

    paper_id: str
    n_findings: int = 0
    n_targets: int = 0      # reference errors (reference mode) or gold (gold mode)
    n_matched: int = 0      # one-to-one matches, so TP in gold mode

    def to_dict(self) -> Dict[str, int]:
        return {
            "paper_id": self.paper_id, "n_findings": self.n_findings,
            "n_targets": self.n_targets, "n_matched": self.n_matched,
        }


# --- metrics, all computed from summed counts so the bootstrap can reuse them --


def _precision(f: int, t: int, m: int) -> Optional[float]:
    return m / f if f else None


def _recall(f: int, t: int, m: int) -> Optional[float]:
    return m / t if t else None


def _f1(f: int, t: int, m: int) -> Optional[float]:
    p, r = _precision(f, t, m), _recall(f, t, m)
    if p is None or r is None or p + r == 0:
        return 0.0 if (p is not None and r is not None) else None
    return 2 * p * r / (p + r)


def _novel_rate(f: int, t: int, m: int) -> Optional[float]:
    return (f - m) / f if f else None


METRICS: Dict[str, Callable[[int, int, int], Optional[float]]] = {
    "precision": _precision,
    "recall": _recall,
    "f1": _f1,
    "novel_rate": _novel_rate,
}

REFERENCE_METRICS = ("recall", "novel_rate")
GOLD_METRICS = ("precision", "recall", "f1")


def _totals(counts: Sequence[PaperCounts]) -> Tuple[int, int, int]:
    return (
        sum(c.n_findings for c in counts),
        sum(c.n_targets for c in counts),
        sum(c.n_matched for c in counts),
    )


def _point(counts: Sequence[PaperCounts], metrics: Sequence[str]) -> Dict[str, Optional[float]]:
    f, t, m = _totals(counts)
    return {name: METRICS[name](f, t, m) for name in metrics}


# ---------------------------------------------------------------------------
# Matching each arm against its targets
# ---------------------------------------------------------------------------


def count_arm(
    findings_by_paper: Dict[str, List[ErrorRecord]],
    targets_by_paper: Dict[str, List[ErrorRecord]],
    matcher: Matcher,
    *,
    include_related: bool = False,
) -> List[PaperCounts]:
    """Match one arm against the targets, per paper."""
    counts: List[PaperCounts] = []
    for paper_id, targets in targets_by_paper.items():
        findings = findings_by_paper.get(paper_id, [])
        matched = match_findings(findings, targets, matcher, include_related=include_related)
        counts.append(PaperCounts(
            paper_id=paper_id,
            n_findings=len(findings),
            n_targets=len(targets),
            n_matched=len(matched),
        ))
    return counts


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def _resample_indices(n: int, draws: int, seed: int) -> List[List[int]]:
    """The paper index sets, drawn once and shared by every arm.

    Sharing them is what makes the arm-vs-arm comparison paired.
    """
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(draws)]


def _percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def bootstrap_ci(
    counts: Sequence[PaperCounts],
    metrics: Sequence[str],
    index_sets: Sequence[Sequence[int]],
    *,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float]]:
    """Percentile CI per metric from a cluster bootstrap over papers."""
    draws: Dict[str, List[float]] = defaultdict(list)
    for indices in index_sets:
        sample = [counts[i] for i in indices]
        for name, value in _point(sample, metrics).items():
            if value is not None:
                draws[name].append(value)
    return {
        name: {
            "lo": round(_percentile(values, alpha / 2), 4),
            "hi": round(_percentile(values, 1 - alpha / 2), 4),
            "n_draws": len(values),
        }
        for name, values in draws.items()
    }


def paired_difference(
    counts_a: Sequence[PaperCounts],
    counts_b: Sequence[PaperCounts],
    metric: str,
    index_sets: Sequence[Sequence[int]],
    *,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Bootstrap the difference ``a - b`` on shared resamples.

    ``p_value`` is the two-sided bootstrap p-value: twice the smaller tail mass
    on the wrong side of zero.  It is a statement about this test set under
    resampling of its papers, not about the population of all ML papers.
    """
    diffs: List[float] = []
    for indices in index_sets:
        a = _point([counts_a[i] for i in indices], [metric])[metric]
        b = _point([counts_b[i] for i in indices], [metric])[metric]
        if a is not None and b is not None:
            diffs.append(a - b)
    if not diffs:
        return {"metric": metric, "n_draws": 0}

    point_a = _point(counts_a, [metric])[metric]
    point_b = _point(counts_b, [metric])[metric]
    n_le = sum(1 for d in diffs if d <= 0)
    n_ge = sum(1 for d in diffs if d >= 0)
    p = min(1.0, 2 * min(n_le, n_ge) / len(diffs))
    return {
        "metric": metric,
        "difference": round((point_a - point_b), 4) if None not in (point_a, point_b) else None,
        "lo": round(_percentile(diffs, alpha / 2), 4),
        "hi": round(_percentile(diffs, 1 - alpha / 2), 4),
        "p_value": round(p, 4),
        "n_draws": len(diffs),
    }


# ---------------------------------------------------------------------------
# The whole comparison
# ---------------------------------------------------------------------------


def score_benchmark(
    predictions: Sequence[ErrorRecord],
    targets_by_paper: Dict[str, List[ErrorRecord]],
    matcher: Matcher,
    *,
    mode: str = "reference",
    include_related: bool = False,
    bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    proposed: str = PROPOSED_ARM,
    per_model: bool = True,
) -> Dict[str, Any]:
    """Score every arm (and every arm x model) against the targets."""
    if mode not in ("reference", "gold"):
        raise ValueError(f"mode must be 'reference' or 'gold', got {mode!r}")
    metrics = list(GOLD_METRICS if mode == "gold" else REFERENCE_METRICS)

    papers = sorted(targets_by_paper)
    if not papers:
        return {"error": "no target papers — is the reference/gold restricted to the test split?"}

    by_arm: Dict[str, List[ErrorRecord]] = defaultdict(list)
    by_arm_model: Dict[Tuple[str, str], List[ErrorRecord]] = defaultdict(list)
    for record in predictions:
        arm = record.variant or record.source_id
        by_arm[arm].append(record)
        by_arm_model[(arm, record.extractor)].append(record)
    if not by_arm:
        return {"error": "no benchmark predictions — run the 'benchmark' stage first"}

    index_sets = _resample_indices(len(papers), bootstrap, seed) if bootstrap else []

    def counts_for(records: Sequence[ErrorRecord]) -> List[PaperCounts]:
        grouped: Dict[str, List[ErrorRecord]] = defaultdict(list)
        for r in records:
            grouped[r.paper_id].append(r)
        # Ordered by `papers` so bootstrap indices mean the same paper in
        # every arm — the pairing depends on it.
        ordered = {p: targets_by_paper[p] for p in papers}
        return count_arm(grouped, ordered, matcher, include_related=include_related)

    arm_counts: Dict[str, List[PaperCounts]] = {}
    per_arm: Dict[str, Any] = {}
    for arm, records in sorted(by_arm.items()):
        counts = counts_for(records)
        arm_counts[arm] = counts
        f, t, m = _totals(counts)
        per_arm[arm] = {
            "n_findings": f, "n_targets": t, "n_matched": m,
            "n_papers": len(counts),
            **{k: (round(v, 4) if v is not None else None)
               for k, v in _point(counts, metrics).items()},
            "ci": bootstrap_ci(counts, metrics, index_sets, alpha=alpha) if index_sets else {},
            "models": sorted({r.extractor for r in records}),
        }

    per_arm_model: Dict[str, Any] = {}
    if per_model:
        for (arm, model), records in sorted(by_arm_model.items()):
            counts = counts_for(records)
            per_arm_model[f"{arm}|{model}"] = {
                **{k: (round(v, 4) if v is not None else None)
                   for k, v in _point(counts, metrics).items()},
                "n_findings": sum(c.n_findings for c in counts),
                "n_matched": sum(c.n_matched for c in counts),
            }

    comparisons: Dict[str, Any] = {}
    if proposed in arm_counts and index_sets:
        for arm, counts in arm_counts.items():
            if arm == proposed:
                continue
            comparisons[f"{proposed}_vs_{arm}"] = {
                metric: paired_difference(
                    arm_counts[proposed], counts, metric, index_sets, alpha=alpha
                )
                for metric in metrics
            }
    elif proposed not in arm_counts:
        comparisons["note"] = (
            f"the proposed arm '{proposed}' is not among the arms run "
            f"({sorted(arm_counts)}); no paired comparison was made"
        )

    return {
        "mode": mode,
        "matcher": matcher.name,
        "metrics": metrics,
        "n_test_papers": len(papers),
        "n_targets": sum(len(v) for v in targets_by_paper.values()),
        "bootstrap_draws": len(index_sets),
        "alpha": alpha,
        "proposed_arm": proposed,
        "per_arm": per_arm,
        "per_arm_model": per_arm_model,
        "comparisons": comparisons,
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def render_markdown(report: Dict[str, Any], arms: Optional[Sequence[Dict[str, Any]]] = None) -> str:
    if "error" in report:
        return f"# Benchmark\n\n**{report['error']}**\n"

    mode = report["mode"]
    metrics = report["metrics"]
    lines = [
        "# Guided error detection on the held-out test set",
        "",
        f"- Test papers: **{report['n_test_papers']}**; targets: "
        f"{report['n_targets']} ({'manually verified gold' if mode == 'gold' else 'mined reviewer reference'})",
        f"- Matcher: `{report['matcher']}`; "
        f"{report['bootstrap_draws']} cluster-bootstrap draws over papers, "
        f"{int((1 - report['alpha']) * 100)}% CIs",
        "",
    ]
    if mode == "reference":
        lines += [
            "> Scored against the **reviewer reference**, which is weak: reviewers "
            "miss errors and are sometimes wrong. `recall` is coverage of what "
            "reviewers reported, and unmatched findings are `novel`, not false "
            "positives. Precision and F1 require the manually verified test set.",
            "",
        ]

    header = "| Arm | Findings | " + " | ".join(m.replace("_", " ") for m in metrics) + " |"
    lines += ["## Arms", "", header, "| --- | ---: |" + " ---: |" * len(metrics)]
    order = sorted(
        report["per_arm"].items(),
        key=lambda kv: -(kv[1].get(metrics[0]) or 0),
    )
    for arm, s in order:
        cells = []
        for metric in metrics:
            value = s.get(metric)
            ci = (s.get("ci") or {}).get(metric)
            cell = f"{value:.3f}" if isinstance(value, float) else "—"
            if ci:
                cell += f" [{ci['lo']:.3f}, {ci['hi']:.3f}]"
            cells.append(cell)
        star = " **(ours)**" if arm == report["proposed_arm"] else ""
        lines.append(f"| `{arm}`{star} | {s['n_findings']} | " + " | ".join(cells) + " |")
    lines.append("")

    comparisons = {k: v for k, v in report["comparisons"].items() if k != "note"}
    if comparisons:
        lines += [
            f"## Paired comparison against `{report['proposed_arm']}`",
            "",
            "Differences are bootstrapped on the same resampled paper sets, so "
            "the between-paper variance the arms share cancels. A CI excluding "
            "zero is the claim the paper can make.",
            "",
            "| Comparison | Metric | Difference | 95% CI | p |",
            "| --- | --- | ---: | :---: | ---: |",
        ]
        for name, per_metric in comparisons.items():
            for metric, d in per_metric.items():
                if not d.get("n_draws"):
                    continue
                significant = "**" if (d["lo"] > 0 or d["hi"] < 0) else ""
                lines.append(
                    f"| {name.replace('_', ' ')} | {metric} "
                    f"| {significant}{d['difference']:+.3f}{significant} "
                    f"| [{d['lo']:+.3f}, {d['hi']:+.3f}] | {d['p_value']:.3f} |"
                )
        lines.append("")
    elif report["comparisons"].get("note"):
        lines += [f"*{report['comparisons']['note']}*", ""]

    if report.get("per_arm_model"):
        lines += ["## Per arm and model", "",
                  "| Arm \\| model | " + " | ".join(metrics) + " |",
                  "| --- |" + " ---: |" * len(metrics)]
        for name, s in sorted(report["per_arm_model"].items()):
            cells = [f"{s[m]:.3f}" if isinstance(s.get(m), float) else "—" for m in metrics]
            lines.append(f"| `{name}` | " + " | ".join(cells) + " |")
        lines.append("")

    if arms:
        lines += ["## Arm definitions", "",
                  "| Arm | System | Source | Modules |", "| --- | --- | --- | ---: |"]
        for arm in arms:
            source = arm.get("taxonomy_path") or "—"
            lines.append(
                f"| `{arm['arm_id']}` | {arm.get('label', arm['arm_id'])} "
                f"| `{source}` | {arm.get('n_modules') or '—'} |"
            )
        lines.append("")
    return "\n".join(lines)
