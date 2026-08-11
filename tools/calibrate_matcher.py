#!/usr/bin/env python3
"""
Turn the annotated ``matcher_calibration.csv`` into a threshold.

Reads the filled sheet plus its ``_key`` file (which holds the similarity that
was withheld from the annotator) and reports, for every candidate cut-off, how
well the embedding matcher reproduces the human same/different judgements.

    python tools/calibrate_matcher.py annotation/matcher_calibration.csv

The sample is **stratified by similarity band, not drawn from the natural
distribution**, so the raw agreement rates are not estimates of corpus-wide
accuracy.  What transfers is the *ranking* of thresholds and the shape of the
trade-off, which is what the choice needs.  Reweighting to the corpus
distribution would be the next refinement if a population estimate is wanted.

``related`` is scored both ways — as a match and as a non-match — because the
pipeline can be run either way (``--include-related``), and which is right is
exactly what the annotation is for.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SAME = {"same", "s", "yes", "y", "1"}
RELATED = {"related", "r", "partial"}
DIFFERENT = {"different", "diff", "d", "no", "n", "0"}


def _load(sheet: Path, key: Path) -> List[Tuple[float, str]]:
    key_by_id: Dict[str, float] = {}
    with open(key, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                key_by_id[row["pair_id"]] = float(row["similarity"])
            except (KeyError, ValueError):
                continue

    pairs: List[Tuple[float, str]] = []
    unlabelled = 0
    unknown: Dict[str, int] = {}
    with open(sheet, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            verdict = (row.get("verdict__same_related_different") or "").strip().lower()
            if not verdict:
                unlabelled += 1
                continue
            if verdict in SAME:
                label = "same"
            elif verdict in RELATED:
                label = "related"
            elif verdict in DIFFERENT:
                label = "different"
            else:
                unknown[verdict] = unknown.get(verdict, 0) + 1
                continue
            similarity = key_by_id.get(row.get("pair_id", ""))
            if similarity is not None:
                pairs.append((similarity, label))

    if unlabelled:
        print(f"note: {unlabelled} row(s) not yet annotated — ignored")
    for verdict, count in unknown.items():
        print(f"note: {count} row(s) with unrecognised verdict {verdict!r} — ignored")
    return pairs


def _score(pairs: List[Tuple[float, str]], threshold: float, related_is_match: bool):
    positives = {"same", "related"} if related_is_match else {"same"}
    tp = fp = fn = tn = 0
    for similarity, label in pairs:
        predicted = similarity >= threshold
        actual = label in positives
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif not predicted and actual:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = (2 * precision * recall / (precision + recall)
          if precision and recall else 0.0)
    accuracy = (tp + tn) / len(pairs) if pairs else None
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy}


def _fmt(value: Optional[float]) -> str:
    return f"{value:.3f}" if isinstance(value, float) else "—"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sheet", nargs="?", default="annotation/matcher_calibration.csv")
    parser.add_argument("--key", default=None)
    parser.add_argument("--step", type=float, default=0.02)
    parser.add_argument("--low", type=float, default=0.45)
    parser.add_argument("--high", type=float, default=0.92)
    args = parser.parse_args()

    sheet = Path(args.sheet)
    key = Path(args.key) if args.key else sheet.with_name(sheet.stem + "_key.csv")
    if not sheet.is_file() or not key.is_file():
        print(f"Need both {sheet} and {key}.")
        return 1

    pairs = _load(sheet, key)
    if not pairs:
        print("No annotated pairs yet — fill in verdict__same_related_different.")
        return 1

    counts = {label: sum(1 for _, l in pairs if l == label)
              for label in ("same", "related", "different")}
    print(f"\n{len(pairs)} annotated pair(s): "
          + ", ".join(f"{k} {v}" for k, v in counts.items()))

    thresholds = []
    t = args.low
    while t <= args.high + 1e-9:
        thresholds.append(round(t, 3))
        t += args.step

    for related_is_match in (False, True):
        title = ("related counts as a MATCH" if related_is_match
                 else "only `same` counts as a match")
        print(f"\n## {title}\n")
        print("| threshold | precision | recall | F1 | accuracy | TP | FP | FN |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        best = None
        for threshold in thresholds:
            s = _score(pairs, threshold, related_is_match)
            if best is None or s["f1"] > best[1]["f1"]:
                best = (threshold, s)
            print(f"| {threshold:.2f} | {_fmt(s['precision'])} | {_fmt(s['recall'])} "
                  f"| {_fmt(s['f1'])} | {_fmt(s['accuracy'])} "
                  f"| {s['tp']} | {s['fp']} | {s['fn']} |")
        if best:
            print(f"\nBest F1 at **--match-threshold {best[0]:.2f}** "
                  f"(F1 {best[1]['f1']:.3f}, precision {_fmt(best[1]['precision'])}, "
                  f"recall {_fmt(best[1]['recall'])})")
            if related_is_match:
                print("  run with --include-related to use this setting")

    print(
        "\nNext: regenerate the gold sheet at the chosen threshold, carrying "
        "over any verdicts already entered:\n"
        "  python tools/make_annotation_sheets.py --only gold --gold-papers 125 \\\n"
        "      --match-threshold <chosen> --carry-over annotation/gold_test_set_subset125.csv\n"
        "then re-score:  python run.py score --mode reference --match-threshold <chosen>"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
