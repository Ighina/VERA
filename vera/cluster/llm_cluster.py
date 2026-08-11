"""
LLM-judge taxonomy induction: induce → merge → assign.

The pool of observed errors will not fit in one context, so induction runs in
three passes:

1. **induce** — shuffled batches of errors, each yielding candidate categories
   with an explicit membership criterion;
2. **merge** — all candidates from all batches consolidated into one taxonomy
   (this is where the same category proposed under five names collapses);
3. **assign** — every error assigned to a consolidated category, in batches.

Shuffling is seeded, so a second run with a different seed gives an
independent partition whose agreement with the first (see
:mod:`vera.cluster.compare`) estimates the stability of the LLM route — the
counterpart of bootstrap stability for the embedding route.
"""

from __future__ import annotations

import logging
import random
from typing import Any, Dict, List, Optional, Sequence

from vera.providers.base import BaseProvider
from vera.wild import prompts
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)


def _batches(items: Sequence[Any], size: int) -> List[List[Any]]:
    return [list(items[i : i + size]) for i in range(0, len(items), size)]


def induce_taxonomy(
    records: List[ErrorRecord],
    provider: BaseProvider,
    *,
    batch_size: int = 40,
    assign_batch_size: int = 60,
    per_batch_min: int = 4,
    per_batch_max: int = 12,
    target_min: int = 8,
    target_max: int = 20,
    random_state: int = 0,
) -> Dict[str, Any]:
    """Induce a taxonomy from ``records`` and assign every record to it."""
    if not records:
        return {"taxonomy": [], "assignments": {}, "candidates": [], "route": "llm"}

    by_id = {r.error_id: r for r in records}

    # --- Pass 1: per-batch candidate categories ---------------------------
    shuffled = list(records)
    random.Random(random_state).shuffle(shuffled)
    candidates: List[Dict[str, Any]] = []

    induce_system = prompts.build_induction_system_prompt(
        target_min=per_batch_min, target_max=per_batch_max
    )
    batches = _batches(shuffled, batch_size)
    logger.info("Induction pass 1: %d batches of up to %d errors", len(batches), batch_size)

    for b, batch in enumerate(batches):
        items = prompts.render_items(batch)
        raw = provider.complete(
            induce_system, prompts.build_induction_user_prompt(items), context=f"induce batch {b}"
        )
        for cat in prompts.parse_categories(raw):
            members = [m for m in cat["member_ids"] if m in by_id]
            candidates.append({
                "id": f"b{b}_{cat['id']}",
                "name": cat["name"],
                "criterion": cat["criterion"],
                "size": len(members),
                "member_ids": members,
                "examples": [by_id[m].text[:200] for m in members[:2]],
            })
        logger.debug("Batch %d/%d produced %d candidates", b + 1, len(batches), len(candidates))

    if not candidates:
        logger.error("Induction produced no candidate categories")
        return {"taxonomy": [], "assignments": {}, "candidates": [], "route": "llm"}

    # --- Pass 2: consolidate ---------------------------------------------
    logger.info("Induction pass 2: consolidating %d candidates", len(candidates))
    merge_raw = provider.complete(
        prompts.build_merge_system_prompt(target_min=target_min, target_max=target_max),
        prompts.build_merge_user_prompt(candidates),
        context="merge",
    )
    taxonomy = prompts.parse_taxonomy(merge_raw)
    if not taxonomy:
        logger.warning("Merge pass failed; falling back to the largest candidates")
        taxonomy = _fallback_taxonomy(candidates, target_max)
    if not any(c["id"] == "other" for c in taxonomy):
        taxonomy.append({
            "id": "other",
            "name": "Other",
            "criterion": "Errors that satisfy no other category's criterion.",
            "parent": "",
            "absorbed": [],
        })

    # --- Pass 3: assign every error --------------------------------------
    logger.info("Induction pass 3: assigning %d errors to %d categories",
                len(records), len(taxonomy))
    assign_system = prompts.build_assignment_system_prompt(taxonomy)
    valid_ids = {c["id"] for c in taxonomy}
    assignments: Dict[str, Dict[str, Any]] = {}

    for b, batch in enumerate(_batches(records, assign_batch_size)):
        items = prompts.render_items(batch)
        raw = provider.complete(
            assign_system, prompts.build_assignment_user_prompt(items), context=f"assign batch {b}"
        )
        parsed = prompts.parse_assignments(raw)
        for record in batch:
            got = parsed.get(record.error_id)
            if got and got["category_id"] in valid_ids:
                assignments[record.error_id] = got
            else:
                # An unassigned or invalid item is 'other' with zero confidence,
                # so it is visible as a failure of the taxonomy rather than
                # silently dropped from the partition.
                assignments[record.error_id] = {"category_id": "other", "confidence": 0.0}

    return {
        "route": "llm",
        "provider": provider.name,
        "random_state": random_state,
        "taxonomy": taxonomy,
        "assignments": assignments,
        "candidates": candidates,
        "sizes": _sizes(assignments),
    }


def _fallback_taxonomy(candidates: List[Dict[str, Any]], target_max: int) -> List[Dict[str, Any]]:
    """Use the largest per-batch candidates when the merge pass fails."""
    ranked = sorted(candidates, key=lambda c: -c["size"])[:target_max]
    return [
        {
            "id": c["id"],
            "name": c["name"],
            "criterion": c["criterion"],
            "parent": "",
            "absorbed": [c["id"]],
        }
        for c in ranked
    ]


def _sizes(assignments: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    sizes: Dict[str, int] = {}
    for a in assignments.values():
        sizes[a["category_id"]] = sizes.get(a["category_id"], 0) + 1
    return dict(sorted(sizes.items(), key=lambda kv: -kv[1]))


# ---------------------------------------------------------------------------
# Naming embedding-derived clusters
# ---------------------------------------------------------------------------


def label_clusters(
    records: List[ErrorRecord],
    labels: Sequence[int],
    representatives: Dict[int, List[int]],
    provider: BaseProvider,
) -> Dict[str, Dict[str, Any]]:
    """Name each embedding cluster from its representative members.

    Turns an anonymous partition into something in the shape of a taxonomy, so
    the two induction routes can be compared as taxonomies and not only as
    partitions.
    """
    system = prompts.build_cluster_labeling_system_prompt()
    sizes: Dict[int, int] = {}
    for label in labels:
        sizes[int(label)] = sizes.get(int(label), 0) + 1

    out: Dict[str, Dict[str, Any]] = {}
    for label, idx in sorted(representatives.items()):
        items = prompts.render_items([records[i] for i in idx])
        raw = provider.complete(
            system,
            prompts.build_cluster_labeling_user_prompt(items, cluster_size=sizes.get(label, len(idx))),
            context=f"label cluster {label}",
        )
        parsed = prompts.parse_cluster_label(raw)
        out[str(label)] = {
            "cluster": int(label),
            "size": sizes.get(label, len(idx)),
            "id": parsed["id"] or f"cluster_{label}",
            "name": parsed["name"] or f"Cluster {label}",
            "criterion": parsed["criterion"],
            "coherent": parsed["coherent"],
            "outliers": parsed["outliers"],
            "representatives": [records[i].error_id for i in idx],
        }
    if -1 in set(int(x) for x in labels):
        out["-1"] = {
            "cluster": -1,
            "size": sizes.get(-1, 0),
            "id": "noise",
            "name": "Noise",
            "criterion": "Points the density-based algorithm assigned to no cluster.",
            "coherent": False,
            "outliers": [],
            "representatives": [],
        }
    return out


def taxonomy_to_yaml_dict(
    taxonomy: List[Dict[str, Any]],
    *,
    sizes: Optional[Dict[str, int]] = None,
    version: str = "induced-v1",
    route: str = "llm",
) -> Dict[str, Any]:
    """Render an induced taxonomy in the shape of ``config/taxonomy_task_based.yaml``.

    Keeping the shape identical is what lets an induced taxonomy be fed back in
    as the ``guided`` condition's taxonomy — the natural follow-up experiment.
    """
    total = sum((sizes or {}).values()) or 1
    modules = []
    for cat in taxonomy:
        n = (sizes or {}).get(cat["id"], 0)
        modules.append({
            "id": cat["id"],
            "name": cat.get("name", cat["id"]),
            "description": cat.get("criterion", ""),
            "parent": cat.get("parent", ""),
            "induced_from": cat.get("absorbed", []),
            "support": n,
            "mass": round(n / total, 4),
        })
    return {
        "version": version,
        "induction_route": route,
        "note": (
            "Induced from observed errors (REVISED_PLAN.md §E4), not hand-written. "
            "'support' is the number of observed errors assigned to the category."
        ),
        "modules": modules,
    }
