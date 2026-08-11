"""
Where the dataset lives, as opposed to where analysis output lives.

The two are different kinds of thing and no longer share a directory:

``data/VERA/``            the dataset — the artefact this work *produces* and
                         would release.  Expensive to make (one LLM call per
                         record), append-only, and never rewritten by an
                         analysis stage.

    error.jsonl              the mined reviewer errors (condition ``mine``)
    zeroshot_error.jsonl     taxonomy-free LLM findings (condition ``wild``)
    guided_error.jsonl       taxonomy-guided findings, if that stage is run
    <name>.units.jsonl       the resume ledger belonging to each of the above

``output/``              everything derived from it — references, evaluations,
                         clusters, benchmark scores.  Cheap to recompute, and
                         safe to delete.

Keeping the dataset out of ``output/`` means "start the analysis over" is
``rm -rf output``, which cannot destroy weeks of API spend.

The zero-shot findings sit beside the mined errors rather than under the
benchmark because they serve two purposes: they are the LLM-vs-human comparison
in the dataset description, and they *are* the zero-shot arm of the benchmark
(see :func:`zeroshot_as_arm`).  Running the arm again would pay twice for the
same call with the same prompt.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

DATA_DIR = "data/VERA"

# condition -> file stem within the dataset directory
CONDITION_FILES: Dict[str, str] = {
    "mine": "error",
    "wild": "zeroshot_error",
    "guided": "guided_error",
}

# The arm id the zero-shot corpus findings stand in for.
ZEROSHOT_ARM = "zeroshot"


def dataset_dir(data_dir: str | Path = DATA_DIR) -> Path:
    path = Path(data_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path


def records_path(condition: str, data_dir: str | Path = DATA_DIR) -> Path:
    """The dataset file a condition is written to and read from."""
    stem = CONDITION_FILES.get(condition)
    if stem is None:
        raise ValueError(
            f"No dataset file for condition {condition!r}. Known: {sorted(CONDITION_FILES)}"
        )
    return Path(data_dir) / f"{stem}.jsonl"


def mined_path(data_dir: str | Path = DATA_DIR) -> Path:
    return records_path("mine", data_dir)


def zeroshot_path(data_dir: str | Path = DATA_DIR) -> Path:
    return records_path("wild", data_dir)


def existing_files(data_dir: str | Path = DATA_DIR) -> List[Path]:
    """Every dataset file that exists, in a stable order."""
    return [
        path for path in (
            records_path(condition, data_dir) for condition in CONDITION_FILES
        ) if path.is_file()
    ]


def load_records(
    data_dir: str | Path = DATA_DIR,
    *,
    conditions: Optional[Sequence[str]] = None,
) -> List:
    """Pool the dataset files into one list of :class:`ErrorRecord`.

    The analysis stages used to read a single mixed file; they now read the
    files for the conditions they need, which is also what lets the zero-shot
    findings be loaded on their own.
    """
    from vera.wild.pipeline import read_records

    wanted = list(conditions) if conditions else list(CONDITION_FILES)
    records: List = []
    for condition in wanted:
        path = records_path(condition, data_dir)
        if not path.is_file():
            continue
        loaded = read_records(path)
        logger.info("Loaded %d %s record(s) from %s", len(loaded), condition, path)
        records.extend(loaded)
    return records


def load_units(data_dir: str | Path = DATA_DIR, *, conditions: Optional[Sequence[str]] = None):
    """Pool the resume ledgers of the dataset files."""
    from vera.wild.pipeline import ledger_path_for, read_units

    units = set()
    for condition in (conditions or CONDITION_FILES):
        units |= read_units(ledger_path_for(records_path(condition, data_dir)))
    return units


def zeroshot_as_arm(records: Iterable, *, arm: str = ZEROSHOT_ARM) -> List:
    """Re-label taxonomy-free corpus findings as the benchmark's zero-shot arm.

    The ``wild`` condition and the benchmark's zero-shot arm are the same
    system: the same prompt, the same absence of a taxonomy, the same output
    schema.  Re-running it under the benchmark would buy identical findings a
    second time, so the existing records are relabelled instead.  ``error_id``
    is left untouched so a record stays traceable to the file it came from.
    """
    return [replace(r, variant=arm, source_id=arm) for r in records if r.is_error]
