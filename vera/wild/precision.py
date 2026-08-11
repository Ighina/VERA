"""
Stratified sampling for the human precision study (§E3).

Precision cannot be estimated from a convenience sample: errors that several
sources agree on are both easier to judge and more likely correct, so a random
draw over-represents the easy cases exactly where the interesting failure modes
live.  The sample is therefore stratified by condition and by corroboration,
and the stratum weights are written alongside it so the population estimate can
be reconstructed rather than guessed.

The round-trip is a plain CSV: annotators fill in ``verdict`` (and
``extraction_faithful`` for reviewer-mined items) and the file is read back.
"""

from __future__ import annotations

import csv
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from vera.wild.matching import Component
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

VERDICTS = (
    "genuine_error",
    "non_error_objection",
    "misread_of_the_paper",
    "unverifiable_from_text",
)

COLUMNS = [
    "error_id", "stratum", "paper_id", "condition", "extractor", "source_id",
    "claim", "description", "location", "evidence", "error_kind",
    "severity", "confidence", "n_corroborating_streams",
    # Filled in by the annotator:
    "verdict", "extraction_faithful", "notes",
]


def _corroboration(components: Sequence[Component]) -> Dict[str, int]:
    """error_id -> number of distinct streams reporting the same distinct error."""
    out: Dict[str, int] = {}
    for c in components:
        for eid in c.error_ids:
            out[eid] = len(c.streams)
    return out


def stratify(
    records: List[ErrorRecord], components: Sequence[Component]
) -> Dict[str, List[ErrorRecord]]:
    """Assign each record to a stratum: condition × corroborated/solitary."""
    corroboration = _corroboration(components)
    strata: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        if not r.is_error:
            strata["mine_non_error"].append(r)
            continue
        corroborated = corroboration.get(r.error_id, 1) > 1
        strata[f"{r.condition}_{'corroborated' if corroborated else 'solitary'}"].append(r)
    return dict(strata)


def sample_for_annotation(
    records: List[ErrorRecord],
    components: Sequence[Component],
    *,
    n: int = 200,
    random_state: int = 0,
    min_per_stratum: int = 10,
) -> Dict[str, Any]:
    """Draw a stratified sample and the weights needed to un-stratify it."""
    strata = stratify(records, components)
    if not strata:
        return {"rows": [], "weights": {}, "strata_sizes": {}}

    rng = random.Random(random_state)
    corroboration = _corroboration(components)

    # Equal-ish allocation across strata, capped by stratum size: the point is
    # to estimate precision *within* each stratum, then reweight.
    per_stratum = max(min_per_stratum, n // len(strata))
    rows: List[Dict[str, Any]] = []
    drawn: Dict[str, int] = {}

    for name, members in sorted(strata.items()):
        take = min(per_stratum, len(members))
        chosen = rng.sample(members, take)
        drawn[name] = take
        for r in chosen:
            rows.append({
                "error_id": r.error_id,
                "stratum": name,
                "paper_id": r.paper_id,
                "condition": r.condition,
                "extractor": r.extractor,
                "source_id": r.source_id,
                "claim": r.claim,
                "description": r.description,
                "location": r.location,
                "evidence": r.evidence,
                "error_kind": r.error_kind,
                "severity": r.severity,
                "confidence": r.confidence,
                "n_corroborating_streams": corroboration.get(r.error_id, 1),
                "verdict": "",
                "extraction_faithful": "",
                "notes": "",
            })

    rng.shuffle(rows)  # so annotators cannot infer the stratum from position
    weights = {
        name: round(len(members) / drawn[name], 4)
        for name, members in strata.items() if drawn.get(name)
    }
    return {
        "rows": rows,
        "weights": weights,
        "strata_sizes": {k: len(v) for k, v in sorted(strata.items())},
        "n_sampled": len(rows),
        "verdicts": list(VERDICTS),
    }


def write_sample(sample: Dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in sample["rows"]:
            writer.writerow(row)
    logger.info("Wrote %d rows for annotation to %s", len(sample["rows"]), path)
    return path


def read_annotations(path: str | Path) -> List[Dict[str, str]]:
    """Read back a filled-in sample, keeping only annotated rows."""
    path = Path(path)
    if not path.is_file():
        return []
    with open(path, encoding="utf-8", newline="") as fh:
        return [row for row in csv.DictReader(fh) if (row.get("verdict") or "").strip()]


def precision_report(
    annotations: List[Dict[str, str]], weights: Optional[Dict[str, float]] = None
) -> Dict[str, Any]:
    """Per-stratum and reweighted precision from filled-in annotations."""
    if not annotations:
        return {"n_annotated": 0}

    by_stratum: Dict[str, List[str]] = defaultdict(list)
    faithful: Dict[str, List[bool]] = defaultdict(list)
    for row in annotations:
        stratum = row.get("stratum", "unknown")
        by_stratum[stratum].append(row["verdict"].strip())
        flag = (row.get("extraction_faithful") or "").strip().lower()
        if flag in ("true", "yes", "1", "false", "no", "0"):
            faithful[stratum].append(flag in ("true", "yes", "1"))

    per_stratum: Dict[str, Any] = {}
    numerator = denominator = 0.0
    for stratum, verdicts in sorted(by_stratum.items()):
        genuine = sum(1 for v in verdicts if v == "genuine_error")
        precision = genuine / len(verdicts)
        weight = (weights or {}).get(stratum, 1.0)
        numerator += precision * weight * len(verdicts)
        denominator += weight * len(verdicts)
        per_stratum[stratum] = {
            "n": len(verdicts),
            "precision": round(precision, 4),
            "verdict_counts": {
                v: sum(1 for x in verdicts if x == v) for v in sorted(set(verdicts))
            },
            "extraction_fidelity": (
                round(sum(faithful[stratum]) / len(faithful[stratum]), 4)
                if faithful.get(stratum) else None
            ),
        }

    return {
        "n_annotated": len(annotations),
        "per_stratum": per_stratum,
        "weighted_precision": round(numerator / denominator, 4) if denominator else None,
        "note": (
            "Weighted precision reweights each stratum by its share of the "
            "population; unweighted per-stratum values are the primary result."
        ),
    }


def annotator_agreement(a: List[Dict[str, str]], b: List[Dict[str, str]]) -> Dict[str, Any]:
    """Cohen's kappa between two annotators over the rows they both judged."""
    va = {r["error_id"]: r["verdict"].strip() for r in a}
    vb = {r["error_id"]: r["verdict"].strip() for r in b}
    shared = sorted(set(va) & set(vb))
    if len(shared) < 2:
        return {"n_shared": len(shared), "cohen_kappa": None}

    xs = [va[i] for i in shared]
    ys = [vb[i] for i in shared]
    observed = sum(1 for x, y in zip(xs, ys) if x == y) / len(shared)
    labels = set(xs) | set(ys)
    expected = sum(
        (xs.count(l) / len(xs)) * (ys.count(l) / len(ys)) for l in labels
    )
    kappa = None if expected >= 1.0 else (observed - expected) / (1 - expected)
    return {
        "n_shared": len(shared),
        "raw_agreement": round(observed, 4),
        "cohen_kappa": round(kappa, 4) if kappa is not None else None,
    }
