"""
Aggregate per-provider category annotations into weak labels.

Input: rows produced by ``CategoryAnnotation`` (one per
paper × module × provider).

Output:
- one weak-label row per paper × module (majority vote across providers,
  with vote counts, mean confidence, pooled evidence);
- agreement statistics (per-module Fleiss' kappa, pairwise provider
  agreement).
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from itertools import combinations
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

LABELS = ("present", "absent", "unverifiable")

# Severity ordering for aggregating severities across annotators
_SEVERITY_ORDER = ["", "cosmetic", "minor", "major", "fatal"]


def aggregate_weak_labels(annotations: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Majority-vote aggregation over providers for each (paper, module).

    The aggregated ``weak_label`` is the modal label; ties yield
    ``"uncertain"``.  Evidence fields pool the highest-confidence
    non-empty evidence among providers voting for the winning label.
    """
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for ann in annotations:
        groups[(ann["paper_id"], ann["module_id"])].append(ann)

    rows: List[Dict[str, Any]] = []
    for (paper_id, module_id), anns in sorted(groups.items()):
        votes = Counter(a["label"] for a in anns)
        top_count = max(votes.values())
        winners = [label for label, c in votes.items() if c == top_count]
        weak_label = winners[0] if len(winners) == 1 else "uncertain"

        # Pool evidence from annotators that voted for the winning label
        # (or all annotators when uncertain), highest confidence first.
        support = [a for a in anns if weak_label == "uncertain" or a["label"] == weak_label]
        support.sort(key=lambda a: -float(a.get("confidence", 0.0)))
        paper_evidence = next((a["paper_evidence"] for a in support if a.get("paper_evidence")), "")
        review_evidence = next((a["review_evidence"] for a in support if a.get("review_evidence")), "")
        location = next((a["location"] for a in support if a.get("location")), "")
        rationale = next((a["rationale"] for a in support if a.get("rationale")), "")

        severities = [a.get("severity", "") for a in support]
        severity = max(severities, key=_SEVERITY_ORDER.index, default="")

        n = len(anns)
        rows.append({
            "paper_id": paper_id,
            "module_id": module_id,
            "module_name": anns[0].get("module_name", module_id),
            "weak_label": weak_label,
            "num_annotators": n,
            "votes": dict(votes),
            "agreement": top_count / n,
            "unanimous": len(votes) == 1,
            "review_flags_any": any(a.get("review_flags") for a in anns),
            "mean_confidence": round(
                sum(float(a.get("confidence", 0.0)) for a in anns) / n, 4
            ),
            "severity": severity,
            "location": location,
            "review_evidence": review_evidence,
            "paper_evidence": paper_evidence,
            "rationale": rationale,
            "providers": sorted(a["provider"] for a in anns),
            "provider_labels": {a["provider"]: a["label"] for a in anns},
        })
    return rows


# ---------------------------------------------------------------------------
# Agreement metrics
# ---------------------------------------------------------------------------


def fleiss_kappa(label_counts: List[Counter]) -> float | None:
    """Fleiss' kappa over items with equal rater counts.

    ``label_counts``: one Counter per item mapping label → #raters.
    Returns None when undefined (fewer than 2 items/raters, or no
    variance in the expected agreement).
    """
    if not label_counts:
        return None
    n = sum(label_counts[0].values())
    if n < 2:
        return None
    items = [c for c in label_counts if sum(c.values()) == n]
    if len(items) < 2:
        return None

    N = len(items)
    # Per-item observed agreement
    p_bar = sum(
        (sum(c[l] ** 2 for l in c) - n) / (n * (n - 1)) for c in items
    ) / N
    # Marginal label proportions
    p_j = {
        label: sum(c.get(label, 0) for c in items) / (N * n)
        for label in LABELS
    }
    p_e = sum(p ** 2 for p in p_j.values())
    if p_e >= 1.0:
        return None
    return (p_bar - p_e) / (1 - p_e)


def compute_agreement(annotations: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute inter-annotator agreement statistics.

    Returns per-module and overall Fleiss' kappa (restricted to items
    rated by the modal number of annotators) plus a pairwise
    provider × provider raw-agreement matrix.
    """
    # Group labels per item
    items: Dict[Tuple[str, str], Dict[str, str]] = defaultdict(dict)
    for ann in annotations:
        items[(ann["paper_id"], ann["module_id"])][ann["provider"]] = ann["label"]

    # Restrict kappa to the modal annotator-count so rater counts match
    counts = Counter(len(v) for v in items.values())
    if not counts:
        return {"overall_fleiss_kappa": None, "per_module_fleiss_kappa": {}, "pairwise_agreement": {}}
    modal_n = counts.most_common(1)[0][0]

    per_module_counts: Dict[str, List[Counter]] = defaultdict(list)
    all_counts: List[Counter] = []
    for (_, module_id), provider_labels in items.items():
        if len(provider_labels) != modal_n:
            continue
        c = Counter(provider_labels.values())
        per_module_counts[module_id].append(c)
        all_counts.append(c)

    per_module_kappa = {
        module_id: fleiss_kappa(cs) for module_id, cs in sorted(per_module_counts.items())
    }

    # Pairwise raw agreement between providers
    pair_totals: Dict[Tuple[str, str], List[int]] = defaultdict(lambda: [0, 0])
    for provider_labels in items.values():
        for p1, p2 in combinations(sorted(provider_labels), 2):
            stats = pair_totals[(p1, p2)]
            stats[1] += 1
            if provider_labels[p1] == provider_labels[p2]:
                stats[0] += 1
    pairwise = {
        f"{p1}|{p2}": round(agree / total, 4)
        for (p1, p2), (agree, total) in sorted(pair_totals.items())
        if total > 0
    }

    return {
        "num_items": len(items),
        "modal_num_annotators": modal_n,
        "num_items_used_for_kappa": len(all_counts),
        "overall_fleiss_kappa": fleiss_kappa(all_counts),
        "per_module_fleiss_kappa": per_module_kappa,
        "pairwise_agreement": pairwise,
    }
