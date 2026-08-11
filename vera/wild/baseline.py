"""
Coverage of pre-defined taxonomies against errors that actually occur (§E4b).

Every observed error is mapped onto a baseline taxonomy by an LLM that is
allowed — and repeatedly instructed — to answer ``none``.  Three quantities
follow, and they are the empirical content of the claim that pre-defined
taxonomies are mis-specified:

- **outside-rate**   — observed errors no module covers (the taxonomy *misses*);
- **dead-module rate** — modules nothing is ever assigned to (the taxonomy
  *over-articulates*);
- **collision/split rates** — induced categories that scatter across modules,
  and modules that swallow several induced categories (*wrong granularity*).

The same three numbers are computed for the induced taxonomy under a held-out
split, so it is judged by the standard it applies to others.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any, Dict, List, Optional

from vera.providers.base import BaseProvider
from vera.wild import prompts
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)


def map_to_baseline(
    records: List[ErrorRecord],
    taxonomy: List[Dict[str, Any]],
    provider: BaseProvider,
    *,
    batch_size: int = 40,
    taxonomy_name: str = "baseline",
) -> Dict[str, Dict[str, Any]]:
    """Map every record onto ``taxonomy``; unmapped records default to ``none``."""
    if not records:
        return {}

    system = prompts.build_mapping_system_prompt(taxonomy, name=taxonomy_name)
    valid = {c["id"] for c in taxonomy} | {"none"}
    mappings: Dict[str, Dict[str, Any]] = {}

    batches = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
    logger.info("Mapping %d errors onto '%s' in %d batches",
                len(records), taxonomy_name, len(batches))

    for b, batch in enumerate(batches):
        raw = provider.complete(
            system,
            prompts.build_mapping_user_prompt(prompts.render_items(batch)),
            context=f"map batch {b}",
        )
        parsed = prompts.parse_mappings(raw)
        for record in batch:
            got = parsed.get(record.error_id)
            if not got or got["module_id"] not in valid:
                if got:
                    logger.debug("Unknown module %r for %s", got["module_id"], record.error_id)
                # A failed or invalid mapping counts as 'none' with zero
                # confidence: it must not silently inflate coverage.
                mappings[record.error_id] = {
                    "module_id": "none", "fit": "none", "also_fits": [],
                    "rationale": "no valid mapping returned", "confidence": 0.0,
                }
            else:
                mappings[record.error_id] = got
    return mappings


def baseline_coverage(
    records: List[ErrorRecord],
    mappings: Dict[str, Dict[str, Any]],
    taxonomy: List[Dict[str, Any]],
    *,
    cluster_map: Optional[Dict[str, str]] = None,
    taxonomy_name: str = "baseline",
) -> Dict[str, Any]:
    """Outside-rate, dead modules, ambiguity and (with clusters) granularity."""
    by_id = {r.error_id: r for r in records}
    mapped = {eid: m for eid, m in mappings.items() if eid in by_id}
    n = len(mapped)
    if not n:
        return {"taxonomy": taxonomy_name, "n_errors": 0}

    module_ids = [c["id"] for c in taxonomy]
    counts: Dict[str, int] = defaultdict(int)
    fits: Dict[str, int] = defaultdict(int)
    ambiguous = 0
    for eid, m in mapped.items():
        counts[m["module_id"]] += 1
        fits[m["fit"]] += 1
        if m.get("also_fits"):
            ambiguous += 1

    outside = counts.get("none", 0)
    dead = [mid for mid in module_ids if counts.get(mid, 0) == 0]

    # Per-condition outside rates: an error type that only the wild condition
    # ever finds, and that no module covers, is the sharpest evidence that the
    # taxonomy constrains what a guided verifier can report.
    per_condition: Dict[str, Dict[str, Any]] = {}
    for condition in ("mine", "wild", "guided"):
        subset = [eid for eid in mapped if by_id[eid].condition == condition]
        if not subset:
            continue
        n_outside = sum(1 for eid in subset if mapped[eid]["module_id"] == "none")
        n_exact = sum(1 for eid in subset if mapped[eid]["fit"] == "exact")
        per_condition[condition] = {
            "n": len(subset),
            "outside_rate": round(n_outside / len(subset), 4),
            "exact_fit_rate": round(n_exact / len(subset), 4),
        }

    result: Dict[str, Any] = {
        "taxonomy": taxonomy_name,
        "n_modules": len(module_ids),
        "n_errors": n,
        # The taxonomy's miss: observed errors it has no category for.
        "outside_rate": round(outside / n, 4),
        "fit_distribution": {k: round(v / n, 4) for k, v in sorted(fits.items())},
        # The taxonomy's over-articulation: categories nothing ever lands in.
        "dead_modules": dead,
        "dead_module_rate": round(len(dead) / len(module_ids), 4) if module_ids else None,
        "ambiguity_rate": round(ambiguous / n, 4),
        "module_mass": {
            mid: round(counts.get(mid, 0) / n, 4)
            for mid in sorted(module_ids, key=lambda m: -counts.get(m, 0))
        },
        "module_counts": {mid: counts.get(mid, 0) for mid in module_ids},
        "per_condition": per_condition,
        "mean_confidence": round(
            sum(m["confidence"] for m in mapped.values()) / n, 4
        ),
    }

    if cluster_map:
        result["granularity"] = granularity_mismatch(mapped, cluster_map)

    # When the guided condition tagged its own findings, its self-tags can be
    # checked against the independent mapping — a measure of whether models
    # apply a taxonomy the way an auditor would.
    guided = [
        eid for eid in mapped
        if by_id[eid].condition == "guided" and by_id[eid].module_id
    ]
    if guided:
        agree = sum(1 for eid in guided if by_id[eid].module_id == mapped[eid]["module_id"])
        self_none = sum(1 for eid in guided if by_id[eid].module_id == "none")
        result["guided_self_tag"] = {
            "n": len(guided),
            "agreement_with_mapping": round(agree / len(guided), 4),
            "self_reported_outside_rate": round(self_none / len(guided), 4),
        }
    return result


def granularity_mismatch(
    mappings: Dict[str, Dict[str, Any]], cluster_map: Dict[str, str]
) -> Dict[str, Any]:
    """How induced categories and baseline modules cut the space differently.

    ``split``: an induced category whose members scatter over several modules —
    the baseline draws a distinction the data does not support, or lumps two
    distinct defects under one module's description.
    ``collapse``: a module absorbing several induced categories — the baseline
    is coarser than the observed structure.
    """
    shared = [eid for eid in mappings if eid in cluster_map]
    if not shared:
        return {"n_shared": 0}

    by_cluster: Dict[str, List[str]] = defaultdict(list)
    by_module: Dict[str, List[str]] = defaultdict(list)
    for eid in shared:
        module = mappings[eid]["module_id"]
        cluster = cluster_map[eid]
        by_cluster[cluster].append(module)
        by_module[module].append(cluster)

    def purity(groups: Dict[str, List[str]]) -> Dict[str, Any]:
        rows = {}
        weighted = 0.0
        total = 0
        for key, values in groups.items():
            counts: Dict[str, int] = defaultdict(int)
            for v in values:
                counts[v] += 1
            top = max(counts.values())
            rows[key] = {
                "n": len(values),
                "n_distinct": len(counts),
                "purity": round(top / len(values), 4),
                "distribution": dict(sorted(counts.items(), key=lambda kv: -kv[1])),
            }
            weighted += top
            total += len(values)
        return {
            "mean_purity": round(weighted / total, 4) if total else None,
            "per_key": dict(sorted(rows.items(), key=lambda kv: -kv[1]["n"])),
        }

    cluster_side = purity(by_cluster)
    module_side = purity(by_module)
    return {
        "n_shared": len(shared),
        "split_of_induced_categories": cluster_side,
        "collapse_of_baseline_modules": module_side,
        "split_rate": round(
            sum(1 for r in cluster_side["per_key"].values() if r["n_distinct"] > 1)
            / max(1, len(cluster_side["per_key"])), 4
        ),
        "collapse_rate": round(
            sum(1 for r in module_side["per_key"].values() if r["n_distinct"] > 1)
            / max(1, len(module_side["per_key"])), 4
        ),
    }


def held_out_split(
    records: List[ErrorRecord], *, held_out_fraction: float = 0.3, random_state: int = 0
) -> Dict[str, List[ErrorRecord]]:
    """Split by *paper*, not by error, for the §E4 cross-validation.

    Splitting by error would leak: the same error reported by three streams
    would appear on both sides, and the induced taxonomy would be evaluated on
    data it was induced from.
    """
    import random

    papers = sorted({r.paper_id for r in records})
    rng = random.Random(random_state)
    rng.shuffle(papers)
    n_held = max(1, int(len(papers) * held_out_fraction))
    held = set(papers[:n_held])
    return {
        "induce": [r for r in records if r.paper_id not in held],
        "held_out": [r for r in records if r.paper_id in held],
    }
