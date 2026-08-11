"""
The benchmark route: the four systems of PAPER_PLAN §4, on the held-out test set.

    zeroshot | paperaudit | spot | induced

Kept apart from the corpus stages on purpose.  The reviewer reference is built
from the ``mine`` records in ``output/wild/``; the systems being *scored against*
that reference write to ``output/benchmark/``, run on test papers only, and
carry their arm in every record and in the resume key.  Nothing a scored system
produces can reach the reference it is scored against.

    python run.py split                    # freeze train/test once
    python run.py induce --split-role train # taxonomy from TRAIN only
    python run.py benchmark --arm zeroshot --arm paperaudit --arm spot --arm induced
    python run.py score --mode reference    # or --mode gold once verified
"""

from vera.benchmark.arms import Arm, build_arms, run_arms
from vera.benchmark.score import render_markdown, score_benchmark
from vera.benchmark.split import Split, load_split, make_split

__all__ = [
    "Arm",
    "build_arms",
    "run_arms",
    "Split",
    "make_split",
    "load_split",
    "score_benchmark",
    "render_markdown",
]
