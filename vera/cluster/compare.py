"""
Compare two partitions of the same error pool.

Used for LLM-route vs embedding-route (§E4a), seed-vs-seed stability, and
induced-vs-baseline-module structure.  The contingency table is returned
alongside the scores because agreement indices say *how much* two partitions
differ and never *where*, and "where" is what a taxonomy claim needs.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


def compare_partitions(
    a: Dict[str, str],
    b: Dict[str, str],
    *,
    label_a: str = "a",
    label_b: str = "b",
    top_contingency: int = 40,
) -> Dict[str, Any]:
    """Score two ``error_id -> category`` maps on their shared items."""
    from sklearn.metrics import (
        adjusted_mutual_info_score,
        adjusted_rand_score,
        completeness_score,
        fowlkes_mallows_score,
        homogeneity_score,
        normalized_mutual_info_score,
        v_measure_score,
    )

    shared = sorted(set(a) & set(b))
    result: Dict[str, Any] = {
        "label_a": label_a,
        "label_b": label_b,
        "n_a": len(a),
        "n_b": len(b),
        "n_shared": len(shared),
        "n_categories_a": len(set(a.values())),
        "n_categories_b": len(set(b.values())),
    }
    if len(shared) < 2:
        logger.warning("Too few shared items (%d) to compare partitions", len(shared))
        return {**result, "adjusted_rand": None}

    xs = [a[i] for i in shared]
    ys = [b[i] for i in shared]

    result.update({
        "adjusted_rand": round(float(adjusted_rand_score(xs, ys)), 4),
        "normalized_mutual_info": round(float(normalized_mutual_info_score(xs, ys)), 4),
        "adjusted_mutual_info": round(float(adjusted_mutual_info_score(xs, ys)), 4),
        "v_measure": round(float(v_measure_score(xs, ys)), 4),
        # Asymmetric: homogeneity asks whether each b-category is pure in a.
        "homogeneity_b_given_a": round(float(homogeneity_score(xs, ys)), 4),
        "completeness_b_given_a": round(float(completeness_score(xs, ys)), 4),
        "fowlkes_mallows": round(float(fowlkes_mallows_score(xs, ys)), 4),
        "contingency": _contingency(xs, ys, top=top_contingency),
        "split_rate_a": _split_rate(xs, ys),
        "split_rate_b": _split_rate(ys, xs),
    })
    return result


def _contingency(xs: List[str], ys: List[str], *, top: int) -> List[Dict[str, Any]]:
    """Co-occurrence counts, largest cells first."""
    counts: Dict[Tuple[str, str], int] = {}
    for x, y in zip(xs, ys):
        counts[(x, y)] = counts.get((x, y), 0) + 1
    ordered = sorted(counts.items(), key=lambda kv: -kv[1])[:top]
    return [{"a": a, "b": b, "n": n} for (a, b), n in ordered]


def _split_rate(xs: List[str], ys: List[str]) -> Dict[str, Any]:
    """How much each category of the first partition scatters across the second.

    ``mean_purity`` is the average, weighted by category size, of the share of
    a category's members that land in its single most common counterpart.  A
    low value means the two partitions cut the space at different angles, not
    merely at a different granularity.
    """
    groups: Dict[str, List[str]] = {}
    for x, y in zip(xs, ys):
        groups.setdefault(x, []).append(y)

    total = len(xs)
    weighted = 0.0
    per_category: Dict[str, Dict[str, Any]] = {}
    for category, members in groups.items():
        counts: Dict[str, int] = {}
        for m in members:
            counts[m] = counts.get(m, 0) + 1
        best = max(counts.values())
        purity = best / len(members)
        weighted += purity * len(members)
        per_category[category] = {
            "n": len(members),
            "n_counterparts": len(counts),
            "purity": round(purity, 4),
        }
    return {
        "mean_purity": round(weighted / total, 4) if total else None,
        "per_category": dict(sorted(per_category.items(), key=lambda kv: -kv[1]["n"])),
    }


def labels_to_map(error_ids: List[str], labels: Any, *, prefix: str = "c") -> Dict[str, str]:
    """Turn an integer label array into an ``error_id -> category`` map."""
    return {
        eid: ("noise" if int(label) == -1 else f"{prefix}{int(label)}")
        for eid, label in zip(error_ids, labels)
    }


def assignments_to_map(assignments: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Turn LLM assignments into an ``error_id -> category`` map."""
    return {eid: a["category_id"] for eid, a in assignments.items()}


def cross_route_summary(
    embedding_map: Dict[str, str],
    llm_map: Dict[str, str],
    *,
    baseline_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """The §E4a comparison, plus both routes against the baseline taxonomy."""
    out: Dict[str, Any] = {
        "embedding_vs_llm": compare_partitions(
            embedding_map, llm_map, label_a="embedding", label_b="llm"
        )
    }
    if baseline_map:
        out["embedding_vs_baseline"] = compare_partitions(
            embedding_map, baseline_map, label_a="embedding", label_b="baseline"
        )
        out["llm_vs_baseline"] = compare_partitions(
            llm_map, baseline_map, label_a="llm", label_b="baseline"
        )
    return out
