#!/usr/bin/env python3
"""
Turn the adjudicated ``gold_test_set.csv`` back into ``gold.jsonl``.

    python tools/gold_from_csv.py annotation/gold_test_set_subset60.csv
    python run.py score --mode gold

Only rows whose verdict is ``error`` become gold entries; ``notanerror`` and
``unverifiable`` are recorded in the summary but excluded, and rows pointing at
another item via ``duplicate_of_item_id`` are dropped so one error is not
counted twice.

The output is restricted to the papers that actually appear in the sheet, and
the tool prints that list — because ``score --mode gold`` treats gold as
*exhaustive* for its papers, and scoring a system on a paper you only skimmed
turns every candidate you never read into a false positive against it.  Pass
the paper list to ``--restrict-papers`` when scoring a partially annotated
sheet.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vera.paths import load_records  # noqa: E402

ERROR_VERDICTS = {"error", "e", "yes", "y", "1", "true"}
NOT_ERROR_VERDICTS = {"notanerror", "not an error", "no", "n", "0", "false"}
UNVERIFIABLE = {"unverifiable", "u", "unclear"}

VALID_SEVERITIES = {"fatal", "major", "minor", "cosmetic", ""}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path")
    parser.add_argument("--out", default="output/benchmark/gold.jsonl")
    parser.add_argument("--data-dir", default="data/VERA")
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.csv_path, encoding="utf-8-sig")))
    if not rows:
        print(f"{args.csv_path} is empty.")
        return 1

    by_id = {r.error_id: r for r in load_records(args.data_dir)}
    verdicts = Counter()
    papers = set()
    gold: List[Dict] = []
    blank = 0

    for row in rows:
        papers.add(row.get("paper_id", ""))
        verdict = (row.get("verdict__error_notanerror_unverifiable") or "").strip().lower()
        if not verdict:
            blank += 1
            continue
        if verdict in ERROR_VERDICTS:
            verdicts["error"] += 1
        elif verdict in NOT_ERROR_VERDICTS:
            verdicts["not_an_error"] += 1
            continue
        elif verdict in UNVERIFIABLE:
            verdicts["unverifiable"] += 1
            continue
        else:
            verdicts[f"unrecognised:{verdict}"] += 1
            continue

        if (row.get("duplicate_of_item_id") or "").strip():
            verdicts["duplicate"] += 1
            continue

        # The representative record carries the text the matcher embeds, so
        # gold entries reuse it rather than the (truncated) CSV text.
        member_ids = [m for m in (row.get("_member_ids") or "").split("|") if m]
        record = next((by_id[m] for m in member_ids if m in by_id), None)
        severity = (row.get("severity__fatal_major_minor_cosmetic") or "").strip().lower()
        if severity not in VALID_SEVERITIES:
            severity = ""

        if record is not None:
            entry = record.to_dict()
        else:
            entry = {
                "paper_id": row.get("paper_id", ""), "source": "paper",
                "source_id": "gold", "claim": row.get("claim", ""),
                "description": row.get("description", ""),
                "location": row.get("location", ""), "evidence": row.get("evidence", ""),
                "error_id": row.get("item_id", ""), "metadata": {},
                "error_kind": "", "objection_kind": "", "verifiability": "",
                "module_id": "", "variant": "",
            }
        entry.update({
            "condition": "gold", "extractor": "human", "source_id": "gold",
            "is_error": True, "confidence": 1.0,
            "severity": severity or entry.get("severity", ""),
            "variant": "",
        })
        entry.setdefault("metadata", {})
        entry["metadata"] = {**(entry.get("metadata") or {}),
                             "annotation_item_id": row.get("item_id", "")}
        gold.append(entry)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for entry in gold:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    annotated_papers = sorted(p for p in papers if p)
    print(f"{args.csv_path}: {len(rows)} rows over {len(annotated_papers)} papers")
    for name, count in verdicts.most_common():
        print(f"  {name:20} {count}")
    if blank:
        print(f"  {'(not yet annotated)':20} {blank}")
    print(f"\nwrote {len(gold)} gold error(s) -> {out}")

    if blank:
        print(
            f"\n! {blank} rows are still blank. Gold mode treats the set as "
            f"exhaustive, so score only the papers you finished:"
        )
    papers_file = out.with_name("gold_papers.json")
    papers_file.write_text(json.dumps(annotated_papers, indent=1), encoding="utf-8")
    print(f"  annotated papers listed in {papers_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
