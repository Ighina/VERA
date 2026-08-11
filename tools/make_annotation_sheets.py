#!/usr/bin/env python3
"""
Build the CSV sheets for the manual annotation passes.

Three independent human tasks, three sheets:

1. ``matcher_calibration.csv`` — pairs of reported errors, stratified over
   embedding similarity, to be judged same / related / different.  This is what
   fixes the matcher threshold: every recall number in the project is
   conditional on it, and at present it is an unvalidated default.
   The similarity is **withheld** from the sheet (it lives in the ``_key`` file)
   so the annotator is not anchored by the number they are being used to
   validate.

2. ``cluster_evaluation.csv`` — intruder-detection tasks over the induced
   clusters: five members of one cluster plus one item from a different
   cluster, shuffled.  An annotator who cannot find the intruder above chance
   is telling you the cluster is not a category.  The intruder's identity is in
   the ``_key`` file.

3. ``gold_test_set.csv`` — every candidate error on the held-out test papers,
   from the reviewer reference and the zero-shot LLM together, de-duplicated
   across the two sources.  Adjudicating this is what turns
   ``score --mode reference`` into ``score --mode gold``.

Sheets are written with the annotator's columns empty and a stable ``*_id``
first column.  Fill them in, keep the id, and feed them back with
``tools/gold_from_csv.py`` (sheet 3) or read them directly (sheets 1 and 2).

    python tools/make_annotation_sheets.py --out annotation
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vera.benchmark.split import load_split  # noqa: E402
from vera.paths import load_records  # noqa: E402
from vera.wild.matching import stream_of  # noqa: E402
from vera.wild.reference import read_reference  # noqa: E402
from vera.wild.schema import ErrorRecord  # noqa: E402

# Similarity bands for the calibration sample.  Deliberately dense around the
# thresholds in play (0.55-0.72), because that is where the decision is made
# and where the recall numbers moved by 4x.
BANDS: List[Tuple[float, float]] = [
    (0.90, 1.01), (0.80, 0.90), (0.72, 0.80),
    (0.66, 0.72), (0.62, 0.66), (0.55, 0.62), (0.45, 0.55),
]


def _write_csv(path: Path, rows: List[Dict[str, Any]], columns: Sequence[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"  {path}  ({len(rows)} rows)")
    return path


def _clean(text: str, limit: int = 600) -> str:
    text = " ".join(str(text or "").split())
    return text[: limit - 1] + "…" if len(text) > limit else text


def _forum_url(paper_id: str) -> str:
    return f"https://openreview.net/forum?id={paper_id.split('/')[-1]}"


# ---------------------------------------------------------------------------
# 1. Matcher calibration
# ---------------------------------------------------------------------------


def sheet_matcher_calibration(
    records: List[ErrorRecord],
    out_dir: Path,
    *,
    per_band: int,
    seed: int,
    max_papers: int,
) -> None:
    """Stratified same/different pairs across similarity bands."""
    from vera.cluster.embeddings import get_embedder
    import numpy as np

    rng = random.Random(seed)
    by_paper: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        if r.is_error:
            by_paper[r.paper_id].append(r)
    papers = [p for p, rs in by_paper.items() if len(rs) >= 2]
    rng.shuffle(papers)
    papers = papers[:max_papers]

    embedder = get_embedder("auto")
    banded: Dict[Tuple[float, float], List[Dict[str, Any]]] = defaultdict(list)

    for paper_id in papers:
        items = by_paper[paper_id]
        vectors = embedder.encode_cached([r.text for r in items], "output/wild/cache")
        matrix = np.vstack(vectors)
        sims = matrix @ matrix.T
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                # Same stream = one annotator's own two findings; they are
                # different errors by construction, so they teach the matcher
                # nothing about cross-annotator sameness.
                if stream_of(items[i]) == stream_of(items[j]):
                    continue
                score = float(sims[i, j])
                for band in BANDS:
                    if band[0] <= score < band[1]:
                        banded[band].append({
                            "paper_id": paper_id, "a": items[i], "b": items[j],
                            "similarity": score,
                        })
                        break

    rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    for band in BANDS:
        pool = banded.get(band, [])
        rng.shuffle(pool)
        for entry in pool[:per_band]:
            a, b = entry["a"], entry["b"]
            pair_id = f"cal_{len(rows) + 1:04d}"
            # Randomise which side is A so the annotator cannot infer the
            # source (reviewer vs model) from the column.
            if rng.random() < 0.5:
                a, b = b, a
            rows.append({
                "pair_id": pair_id,
                "paper_id": entry["paper_id"],
                "forum_url": _forum_url(entry["paper_id"]),
                "statement_A": _clean(a.text),
                "location_A": _clean(a.location, 120),
                "statement_B": _clean(b.text),
                "location_B": _clean(b.location, 120),
                "verdict__same_related_different": "",
                "notes": "",
            })
            key_rows.append({
                "pair_id": pair_id,
                "similarity": round(entry["similarity"], 4),
                "band": f"{band[0]:.2f}-{band[1]:.2f}",
                "a_error_id": a.error_id, "b_error_id": b.error_id,
                "a_source": f"{a.condition}:{a.extractor}",
                "b_source": f"{b.condition}:{b.extractor}",
            })

    rng.shuffle(rows)  # bands must not be guessable from row order
    order = {r["pair_id"]: i for i, r in enumerate(rows)}
    key_rows.sort(key=lambda r: order[r["pair_id"]])

    _write_csv(out_dir / "matcher_calibration.csv", rows, [
        "pair_id", "paper_id", "forum_url",
        "statement_A", "location_A", "statement_B", "location_B",
        "verdict__same_related_different", "notes",
    ])
    _write_csv(out_dir / "matcher_calibration_key.csv", key_rows, [
        "pair_id", "similarity", "band", "a_error_id", "b_error_id",
        "a_source", "b_source",
    ])


# ---------------------------------------------------------------------------
# 2. Cluster evaluation
# ---------------------------------------------------------------------------


def sheet_cluster_evaluation(
    records: List[ErrorRecord],
    clusters_path: Path,
    out_dir: Path,
    *,
    tasks_per_cluster: int,
    members_per_task: int,
    seed: int,
) -> None:
    """Intruder-detection tasks over an induced partition."""
    if not clusters_path.is_file():
        print(f"  ! {clusters_path} not found — skipping the cluster sheet "
              f"(run: python run.py cluster --split-role train)")
        return

    payload = json.loads(clusters_path.read_text(encoding="utf-8"))
    assignments = payload.get("assignments") or {}
    by_id = {r.error_id: r for r in records}

    members: Dict[str, List[str]] = defaultdict(list)
    for error_id, entry in assignments.items():
        cluster = entry.get("category_id") if isinstance(entry, dict) else entry
        if error_id in by_id:
            members[str(cluster)].append(error_id)

    clusters = {c: ids for c, ids in members.items() if len(ids) > members_per_task}
    if len(clusters) < 2:
        print("  ! fewer than two usable clusters — skipping the cluster sheet")
        return

    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    letters = "ABCDEFGH"

    for cluster_id, ids in sorted(clusters.items()):
        others = [c for c in clusters if c != cluster_id]
        for t in range(tasks_per_cluster):
            task_id = f"clu_{cluster_id}_{t + 1:02d}"
            chosen = rng.sample(ids, members_per_task)
            intruder_cluster = rng.choice(others)
            intruder = rng.choice(clusters[intruder_cluster])
            if intruder in chosen:
                continue
            items = [(error_id, False) for error_id in chosen] + [(intruder, True)]
            rng.shuffle(items)
            for position, (error_id, is_intruder) in enumerate(items):
                rows.append({
                    "task_id": task_id,
                    "item": letters[position],
                    "statement": _clean(by_id[error_id].text, 400),
                    "mark_intruder__x": "",
                    "cluster_is_coherent__y_n": "",  # fill once per task, on item A
                    "notes": "",
                })
                key_rows.append({
                    "task_id": task_id, "item": letters[position],
                    "error_id": error_id, "is_intruder": int(is_intruder),
                    "home_cluster": intruder_cluster if is_intruder else cluster_id,
                })

    _write_csv(out_dir / "cluster_evaluation.csv", rows, [
        "task_id", "item", "statement",
        "mark_intruder__x", "cluster_is_coherent__y_n", "notes",
    ])
    _write_csv(out_dir / "cluster_evaluation_key.csv", key_rows, [
        "task_id", "item", "error_id", "is_intruder", "home_cluster",
    ])
    print(f"    {len(clusters)} clusters, {len(rows) // (members_per_task + 1)} tasks; "
          f"chance accuracy = {1 / (members_per_task + 1):.2f}")


# ---------------------------------------------------------------------------
# 4. Stratified adjudication by disagreement pattern
# ---------------------------------------------------------------------------


def sheet_pattern_adjudication(
    candidates_path: Path,
    out_dir: Path,
    *,
    per_stratum: int,
    seed: int,
) -> None:
    """Sample candidates stratified by (human votes, LLM votes) pattern.

    The exhaustive gold sheet answers "how do the systems score"; this one
    answers "is the reference any good".  They need different samples: rare
    patterns — above all LLM-consensus-with-no-human — carry nearly all the
    information about reviewer coverage but are a rounding error at natural
    frequency, so they are over-sampled here and a ``sampling_weight`` is
    recorded to undo that at estimation time.  Analysing this sheet without
    the weights would overstate exactly the patterns it deliberately enriches.
    """
    if not candidates_path.is_file():
        print(f"  ! {candidates_path} not found — skipping "
              f"(run: python run.py candidates --split-role test)")
        return

    from vera.estimate.candidates import Candidate

    candidates: List[Candidate] = []
    with open(candidates_path, encoding="utf-8", newline="") as fh:
        for line in fh:
            if line.strip():
                candidates.append(Candidate.from_dict(json.loads(line)))
    if not candidates:
        print("  ! the candidate universe is empty")
        return

    by_pattern: Dict[str, List[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_pattern[candidate.pattern].append(candidate)

    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    for pattern, pool in sorted(by_pattern.items()):
        take = min(per_stratum, len(pool))
        drawn = rng.sample(pool, take)
        weight = len(pool) / take  # inverse inclusion probability
        for candidate in drawn:
            # The stratum, the vote counts and the weight all live in the key
            # file. Showing an adjudicator that three LLMs and no human flagged
            # an item would bias precisely the per-channel precision this sheet
            # exists to estimate.
            key_rows.append({
                "item_id": f"adj_{candidate.representative_id}",
                "stratum": pattern,
                "stratum_size": len(pool),
                "sampling_weight": round(weight, 4),
                "n_reviewers_flagged": candidate.k_reviewers,
                "n_reviewers_total": candidate.n_reviewers,
                "n_llms_flagged": candidate.k_llm,
                "candidate_id": candidate.candidate_id,
            })
            rows.append({
                "item_id": f"adj_{candidate.representative_id}",
                "paper_id": candidate.paper_id,
                "forum_url": _forum_url(candidate.paper_id),
                "claim": _clean(candidate.claim, 400),
                "description": _clean(candidate.description, 700),
                "location": _clean(candidate.location, 160),
                "evidence": _clean(candidate.evidence, 700),
                "verdict__error_notanerror_unverifiable": "",
                "confidence__high_medium_low": "",
                "notes": "",
            })

    rng.shuffle(rows)
    order = {r["item_id"]: i for i, r in enumerate(rows)}
    key_rows.sort(key=lambda r: order[r["item_id"]])
    _write_csv(out_dir / "pattern_adjudication.csv", rows, [
        "item_id", "paper_id", "forum_url",
        "claim", "description", "location", "evidence",
        "verdict__error_notanerror_unverifiable",
        "confidence__high_medium_low", "notes",
    ])
    _write_csv(out_dir / "pattern_adjudication_key.csv", key_rows, [
        "item_id", "stratum", "stratum_size", "sampling_weight",
        "n_reviewers_flagged", "n_reviewers_total", "n_llms_flagged",
        "candidate_id",
    ])
    print(f"    {len(by_pattern)} strata, up to {per_stratum} each; "
          f"weights recorded for reweighting")


# ---------------------------------------------------------------------------
# 3. The gold test set
# ---------------------------------------------------------------------------


def sheet_gold_test_set(
    reference_path: Path,
    records: List[ErrorRecord],
    split,
    out_dir: Path,
    *,
    match_threshold: float,
    seed: int,
    gold_papers: int = 0,
    carry_over: Optional[Path] = None,
) -> None:
    """Every candidate error on the test papers, de-duplicated across sources."""
    from vera.cluster.embeddings import get_embedder
    from vera.wild.matching import EmbeddingMatcher, align_groups

    test_papers = set(split.test)
    reference = [
        e for e in read_reference(reference_path)
        if e.paper_id in test_papers and e.is_error
    ]
    by_id = {r.error_id: r for r in records}

    ref_records: Dict[str, List[ErrorRecord]] = defaultdict(list)
    ref_by_error: Dict[str, Any] = {}
    for entry in reference:
        record = by_id.get(entry.representative_id)
        if record is None:
            continue
        ref_records[entry.paper_id].append(record)
        ref_by_error[record.error_id] = entry

    llm_records: Dict[str, List[ErrorRecord]] = defaultdict(list)
    for r in records:
        if r.condition == "wild" and r.is_error and r.paper_id in test_papers:
            llm_records[r.paper_id].append(r)

    matcher = EmbeddingMatcher(
        get_embedder("auto"), threshold=match_threshold,
        related_threshold=match_threshold, cache_dir="output/wild/cache",
    )

    rows: List[Dict[str, Any]] = []
    for paper_id in sorted(test_papers):
        groups: Dict[str, List[ErrorRecord]] = {}
        if ref_records.get(paper_id):
            groups["reviewers"] = ref_records[paper_id]
        for r in llm_records.get(paper_id, []):
            groups.setdefault(f"llm:{r.extractor}", []).append(r)
        if not groups:
            continue

        # Conservative merging: at this threshold the matcher under-merges, so
        # the annotator may see one error twice, which costs a little time.
        # Over-merging would hide a distinct error entirely, which costs a
        # gold-set entry — the asymmetry decides the direction.
        components, _ = align_groups(groups, matcher)
        for component in components:
            member_ids = [e for e in component.error_ids if e in by_id]
            if not member_ids:
                continue
            members = [by_id[e] for e in member_ids]
            lead = max(members, key=lambda m: (m.condition == "mine", m.confidence))
            entry = next((ref_by_error[m.error_id] for m in members
                          if m.error_id in ref_by_error), None)
            llm_models = sorted({m.extractor for m in members if m.condition == "wild"})
            rows.append({
                # Derived from the lead record, not from row position: the
                # sheet is regenerated once the matcher threshold is
                # calibrated, and a positional id would orphan every verdict
                # already entered.
                "item_id": f"gold_{lead.error_id}",
                "paper_id": paper_id,
                "forum_url": _forum_url(paper_id),
                "reported_by": (
                    "reviewers+llm" if entry and llm_models
                    else "reviewers" if entry else "llm"
                ),
                "n_reviewers": entry.n_reviewers if entry else 0,
                "n_llm_models": len(llm_models),
                "claim": _clean(lead.claim, 400),
                "description": _clean(lead.description, 700),
                "location": _clean(lead.location, 160),
                "evidence": _clean(lead.evidence, 700),
                "reported_severity": lead.severity,
                "reported_verifiability": lead.verifiability,
                "verdict__error_notanerror_unverifiable": "",
                "severity__fatal_major_minor_cosmetic": "",
                "duplicate_of_item_id": "",
                "notes": "",
                "_member_ids": "|".join(member_ids),
            })

    if carry_over is not None:
        rows = _carry_over(rows, carry_over)

    # Most-corroborated first within a paper: if the budget runs out, the items
    # that were dropped are the weakest-evidenced ones.
    rows.sort(key=lambda r: (r["paper_id"], -r["n_reviewers"], -r["n_llm_models"]))
    _write_csv(out_dir / "gold_test_set.csv", rows, [
        "item_id", "paper_id", "forum_url", "reported_by",
        "n_reviewers", "n_llm_models",
        "claim", "description", "location", "evidence",
        "reported_severity", "reported_verifiability",
        "verdict__error_notanerror_unverifiable",
        "severity__fatal_major_minor_cosmetic",
        "duplicate_of_item_id", "notes", "_member_ids",
    ])
    n_papers = len({r["paper_id"] for r in rows})
    both = sum(1 for r in rows if r["reported_by"] == "reviewers+llm")
    print(f"    {len(rows)} candidates over {n_papers} test papers "
          f"({both} reported by both reviewers and an LLM)")

    # Gold mode treats the annotated set as exhaustive for its papers, so a
    # budget is spent on FEWER PAPERS ANNOTATED FULLY, never on a skim of all
    # of them: a partially annotated paper turns every unreviewed candidate
    # into a false positive against the systems.
    if gold_papers and gold_papers < n_papers:
        rng = random.Random(seed)
        chosen = set(rng.sample(sorted({r["paper_id"] for r in rows}), gold_papers))
        subset = [r for r in rows if r["paper_id"] in chosen]
        _write_csv(out_dir / f"gold_test_set_subset{gold_papers}.csv", subset,
                   list(rows[0].keys()))
        print(f"    subset: {len(subset)} candidates over {gold_papers} papers "
              f"(annotate these FULLY rather than skimming all {n_papers})")


ANNOTATOR_COLUMNS = (
    "verdict__error_notanerror_unverifiable",
    "severity__fatal_major_minor_cosmetic",
    "duplicate_of_item_id",
    "notes",
)


def _carry_over(rows: List[Dict[str, Any]], previous: Path) -> List[Dict[str, Any]]:
    """Copy verdicts from an earlier filled sheet, matched on ``item_id``."""
    if not previous.is_file():
        print(f"  ! --carry-over {previous} not found; sheet written empty")
        return rows
    done: Dict[str, Dict[str, str]] = {}
    with open(previous, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get(ANNOTATOR_COLUMNS[0]) or "").strip():
                done[row.get("item_id", "")] = row

    carried = 0
    for row in rows:
        prior = done.get(row["item_id"])
        if not prior:
            continue
        for column in ANNOTATOR_COLUMNS:
            if prior.get(column):
                row[column] = prior[column]
        carried += 1
    lost = len(done) - carried
    print(f"    carried over {carried} verdict(s) from {previous.name}"
          + (f"; {lost} no longer match an item (merging changed)" if lost else ""))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="annotation")
    parser.add_argument("--data-dir", default="data/VERA")
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--calibration-per-band", type=int, default=45)
    parser.add_argument("--calibration-papers", type=int, default=120)
    parser.add_argument("--cluster-tasks", type=int, default=12)
    parser.add_argument("--cluster-members", type=int, default=5)
    parser.add_argument("--match-threshold", type=float, default=0.72)
    parser.add_argument("--carry-over", default=None,
                        help="gold sheet: copy verdicts from this filled sheet, "
                             "matched on item_id (use when regenerating at a "
                             "calibrated threshold)")
    parser.add_argument("--gold-papers", type=int, default=125,
                        help="also write a subset sheet covering this many test "
                             "papers exhaustively (0 = full sheet only)")
    parser.add_argument("--per-stratum", type=int, default=40,
                        help="patterns sheet: candidates sampled per disagreement pattern")
    parser.add_argument("--only",
                        choices=["calibration", "clusters", "gold", "patterns"],
                        default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    records = load_records(args.data_dir)
    split = load_split(args.output_dir)
    if split is None:
        print("No split found — run: python run.py split")
        return 1

    print(f"Writing annotation sheets to {out_dir}/")
    if args.only in (None, "calibration"):
        print("\n1. matcher calibration")
        sheet_matcher_calibration(
            records, out_dir, per_band=args.calibration_per_band,
            seed=args.seed, max_papers=args.calibration_papers,
        )
    if args.only in (None, "clusters"):
        print("\n2. cluster evaluation")
        sheet_cluster_evaluation(
            records, Path(args.output_dir) / "wild" / "clusters_embedding.json",
            out_dir, tasks_per_cluster=args.cluster_tasks,
            members_per_task=args.cluster_members, seed=args.seed,
        )
    if args.only in (None, "gold"):
        print("\n3. gold test set")
        sheet_gold_test_set(
            Path(args.output_dir) / "wild" / "reference.jsonl", records, split,
            out_dir, match_threshold=args.match_threshold, seed=args.seed,
            gold_papers=args.gold_papers,
            carry_over=Path(args.carry_over) if args.carry_over else None,
        )
    if args.only in (None, "patterns"):
        print("\n4. stratified pattern adjudication")
        sheet_pattern_adjudication(
            Path(args.output_dir) / "wild" / "candidates.jsonl", out_dir,
            per_stratum=args.per_stratum, seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
