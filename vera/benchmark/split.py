"""
The train/test split, frozen to disk.

PAPER_PLAN §3.1: the taxonomy is induced on the training papers and the four
systems are compared on a **strictly held-out** test set.  That only means
anything if the split is decided once and never drifts, so it is written to
``output/benchmark/split.json`` and every later stage reads it back rather than
recomputing.  Re-running with a different ratio or seed is refused unless
``force`` is passed: a split that quietly changes between the induction run and
the benchmark run would leak the test set without anyone noticing.

Assignment is by a hash of the paper id, not by shuffling a list, so the split
is stable when papers are added to the corpus: a paper already in train stays
in train when the scrape grows, and only the new papers are assigned.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

logger = logging.getLogger(__name__)

ROLES = ("train", "test")


def _bucket(paper_id: str, seed: int) -> float:
    """Deterministic value in [0, 1) for a paper id."""
    digest = hashlib.sha256(f"{seed}||{paper_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


@dataclass
class Split:
    """Which papers are train, which are test, and which seed the induction."""

    seed: int = 0
    test_ratio: float = 0.3
    train: List[str] = field(default_factory=list)
    test: List[str] = field(default_factory=list)
    induction_sample: List[str] = field(default_factory=list)
    created: str = ""

    def role_of(self, paper_id: str) -> str:
        if paper_id in self._test_set:
            return "test"
        if paper_id in self._train_set:
            return "train"
        return "unassigned"

    def __post_init__(self) -> None:
        self._train_set = set(self.train)
        self._test_set = set(self.test)

    def papers(self, role: str) -> List[str]:
        if role == "train":
            return list(self.train)
        if role == "test":
            return list(self.test)
        if role in ("all", "", None):
            return [*self.train, *self.test]
        if role == "induction":
            return list(self.induction_sample)
        raise ValueError(f"Unknown split role {role!r}. Known: train, test, induction, all")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed": self.seed,
            "test_ratio": self.test_ratio,
            "created": self.created,
            "n_train": len(self.train),
            "n_test": len(self.test),
            "n_induction_sample": len(self.induction_sample),
            "train": sorted(self.train),
            "test": sorted(self.test),
            "induction_sample": sorted(self.induction_sample),
        }

    @classmethod
    def from_dict(cls, row: Dict[str, Any]) -> "Split":
        return cls(
            seed=int(row.get("seed", 0)),
            test_ratio=float(row.get("test_ratio", 0.3)),
            train=list(row.get("train", [])),
            test=list(row.get("test", [])),
            induction_sample=list(row.get("induction_sample", [])),
            created=str(row.get("created", "")),
        )


def split_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / "benchmark" / "split.json"


def load_split(output_dir: str | Path) -> Optional[Split]:
    path = split_path(output_dir)
    if not path.is_file():
        return None
    return Split.from_dict(json.loads(path.read_text(encoding="utf-8")))


def make_split(
    paper_ids: Iterable[str],
    output_dir: str | Path,
    *,
    seed: int = 0,
    test_ratio: float = 0.3,
    induction_sample: int = 200,
    force: bool = False,
) -> Split:
    """Create or extend the frozen split.

    An existing split is extended, never rewritten: papers already assigned keep
    their role and only unseen ones are added, so growing the corpus cannot move
    a paper from train to test.
    """
    paper_ids = sorted(set(paper_ids))
    if not paper_ids:
        raise ValueError("no papers to split")

    existing = load_split(output_dir)
    if existing and not force:
        if existing.seed != seed or abs(existing.test_ratio - test_ratio) > 1e-9:
            raise ValueError(
                f"A split already exists with seed={existing.seed}, "
                f"test_ratio={existing.test_ratio}; refusing to change it to "
                f"seed={seed}, test_ratio={test_ratio}. Pass force=True only if "
                f"you intend to invalidate every result computed against it."
            )
        known = set(existing.train) | set(existing.test)
        added = [p for p in paper_ids if p not in known]
        if not added:
            logger.info("Split unchanged: %d train / %d test",
                        len(existing.train), len(existing.test))
            return existing
        logger.info("Extending the split with %d new paper(s)", len(added))
        train, test = list(existing.train), list(existing.test)
        for paper_id in added:
            (test if _bucket(paper_id, seed) < test_ratio else train).append(paper_id)
        split = Split(
            seed=seed, test_ratio=test_ratio, train=train, test=test,
            induction_sample=existing.induction_sample, created=existing.created,
        )
    else:
        train, test = [], []
        for paper_id in paper_ids:
            (test if _bucket(paper_id, seed) < test_ratio else train).append(paper_id)
        split = Split(
            seed=seed, test_ratio=test_ratio, train=train, test=test,
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )

    # PAPER_PLAN §3.2: induce from a sample of train rather than all of it —
    # categorical themes saturate long before the corpus does, and extraction
    # on the remainder is redundant spend.
    if induction_sample and len(split.induction_sample) < min(induction_sample, len(split.train)):
        rng = random.Random(seed)
        pool = sorted(split.train)
        rng.shuffle(pool)
        split.induction_sample = sorted(pool[:induction_sample])

    write_split(split, output_dir)
    return split


def write_split(split: Split, output_dir: str | Path) -> Path:
    path = split_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split.to_dict(), indent=2), encoding="utf-8")
    logger.info(
        "Split written to %s: %d train (%d sampled for induction) / %d test",
        path, len(split.train), len(split.induction_sample), len(split.test),
    )
    return path


def filter_by_role(records: Sequence[Any], split: Optional[Split], role: str) -> List[Any]:
    """Keep records whose ``paper_id`` is in the given role of the split."""
    if split is None or role in ("all", "", None):
        return list(records)
    wanted = set(split.papers(role))
    return [r for r in records if getattr(r, "paper_id", None) in wanted]
