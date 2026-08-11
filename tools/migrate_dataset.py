#!/usr/bin/env python3
"""
Move the corpus out of ``output/`` and into the dataset directory.

Earlier runs wrote every condition into one ``output/wild/errors.jsonl``.  The
dataset now lives in ``data/VERA/``, split by condition, so that deleting the
analysis outputs cannot destroy weeks of API spend:

    output/wild/errors.jsonl        ->  data/VERA/error.jsonl           (mine)
                                        data/VERA/zeroshot_error.jsonl  (wild)
                                        data/VERA/guided_error.jsonl    (guided)
    output/wild/errors.units.jsonl  ->  the matching *.units.jsonl ledgers

Copies rather than moves, and refuses to overwrite a non-empty destination
unless ``--force``: the source is irreplaceable, so the safe failure is to do
nothing.  Run with ``--check`` first to see the counts without writing.

    python tools/migrate_dataset.py --check
    python tools/migrate_dataset.py
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vera.paths import CONDITION_FILES, records_path  # noqa: E402


def _read(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.is_file():
        return rows
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"  ! skipping unparseable line {path.name}:{line_no}")
    return rows


def _write(rows: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="output/wild/errors.jsonl")
    parser.add_argument("--data-dir", default="data/VERA")
    parser.add_argument("--check", action="store_true", help="report, write nothing")
    parser.add_argument("--force", action="store_true",
                        help="overwrite non-empty destination files")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_file():
        print(f"Nothing to migrate: {source} does not exist.")
        return 0

    records = _read(source)
    ledger_src = source.with_suffix(".units.jsonl")
    units = _read(ledger_src)

    by_condition: Dict[str, List[dict]] = {}
    for row in records:
        by_condition.setdefault(row.get("condition", "?"), []).append(row)
    units_by_condition: Dict[str, List[dict]] = {}
    for row in units:
        units_by_condition.setdefault(row.get("condition", "?"), []).append(row)

    print(f"{source}: {len(records):,} records, {len(units):,} ledger rows")
    for condition, rows in sorted(by_condition.items()):
        papers = len({r.get("paper_id") for r in rows})
        errors = sum(1 for r in rows if r.get("is_error"))
        target = records_path(condition, args.data_dir) if condition in CONDITION_FILES else None
        print(
            f"  {condition:8} {len(rows):>7,} records ({errors:,} errors) over "
            f"{papers:>4} papers, {len(units_by_condition.get(condition, [])):>6,} units"
            f"  ->  {target if target else 'NO MAPPING — will be left behind'}"
        )

    unknown = set(by_condition) - set(CONDITION_FILES)
    if unknown:
        print(f"\n! conditions with no dataset file: {sorted(unknown)}")

    if args.check:
        print("\n--check: nothing written.")
        return 0

    for condition, rows in sorted(by_condition.items()):
        if condition not in CONDITION_FILES:
            continue
        target = records_path(condition, args.data_dir)
        ledger = target.with_suffix(".units.jsonl")
        for path in (target, ledger):
            if path.is_file() and path.stat().st_size > 0 and not args.force:
                print(f"\nRefusing to overwrite non-empty {path} (pass --force).")
                return 1
        _write(rows, target)
        _write(units_by_condition.get(condition, []), ledger)
        print(f"wrote {len(rows):,} records -> {target}")
        print(f"wrote {len(units_by_condition.get(condition, [])):,} units -> {ledger}")

    print(
        f"\nDone. {source} is left untouched; delete it once you have verified "
        f"the new files."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
