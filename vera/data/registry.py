"""
Dataset registry — unified access to multiple peer-review datasets.

Every loader yields samples in the same schema (see ``vera.data.loader``):

    {
      "paper_id":    str,   # unique, prefixed with dataset/venue
      "full_text":   str,   # concatenated paper text
      "full_review": str,   # concatenated peer-review text
      "reviews":     list,  # per-reviewer blocks [{reviewer_id, text, scores}]
      "metadata":    dict,  # conference, accepted, title, ...
    }

Registered datasets:

- ``peerread``:   the PeerRead corpus on disk (default).
- ``openreview``: live fetch of rejected submissions + reviews from the
                  OpenReview API v2 (e.g. ICLR 2024/2025), cached locally.
- ``jsonl``:      any pre-converted dataset stored as JSONL with the
                  unified schema (use this for NLPeer, ASAP-Review, etc.).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

LoaderFn = Callable[..., Iterator[Dict[str, Any]]]

_DATASET_REGISTRY: Dict[str, LoaderFn] = {}


def register_dataset(name: str) -> Callable[[LoaderFn], LoaderFn]:
    """Decorator to register a dataset loader under ``name``."""

    def deco(fn: LoaderFn) -> LoaderFn:
        _DATASET_REGISTRY[name] = fn
        return fn

    return deco


def list_datasets() -> List[str]:
    return list(_DATASET_REGISTRY.keys())


def load_dataset(name: str, **kwargs: Any) -> Iterator[Dict[str, Any]]:
    """Load a registered dataset by name, yielding unified samples."""
    fn = _DATASET_REGISTRY.get(name.lower())
    if fn is None:
        raise ValueError(f"Unknown dataset '{name}'. Known: {list_datasets()}")
    return fn(**kwargs)


# ---------------------------------------------------------------------------
# PeerRead
# ---------------------------------------------------------------------------


@register_dataset("peerread")
def _load_peerread(
    *,
    data_root: str | Path,
    splits: Optional[List[str]] = None,
    conferences: Optional[List[str]] = None,
    require_reviews: bool = True,
    only_rejected: bool = True,
    **_ignored: Any,
) -> Iterator[Dict[str, Any]]:
    from vera.data.loader import load_processed_samples

    yield from load_processed_samples(
        data_root,
        splits=splits,
        conferences=conferences,
        require_reviews=require_reviews,
        only_rejected=only_rejected,
    )


# ---------------------------------------------------------------------------
# OpenReview (live API)
# ---------------------------------------------------------------------------


@register_dataset("openreview")
def _load_openreview(
    *,
    venues: Optional[List[str]] = None,
    only_rejected: bool = True,
    cache_dir: str | Path = "data/openreview_cache",
    max_papers: Optional[int] = None,
    **_ignored: Any,
) -> Iterator[Dict[str, Any]]:
    from vera.data.openreview_loader import load_openreview_samples

    yield from load_openreview_samples(
        venues=venues,
        only_rejected=only_rejected,
        cache_dir=cache_dir,
        max_papers=max_papers,
    )


# ---------------------------------------------------------------------------
# Generic JSONL (pre-converted datasets: NLPeer, ASAP-Review, ...)
# ---------------------------------------------------------------------------


@register_dataset("jsonl")
def _load_jsonl(
    *,
    data_root: str | Path,
    only_rejected: bool = True,
    require_reviews: bool = True,
    **_ignored: Any,
) -> Iterator[Dict[str, Any]]:
    """Load unified-schema samples from a JSONL file or directory of them.

    Acceptance is read from ``metadata.accepted`` (True/False/None).  As
    with PeerRead, ``only_rejected`` keeps only ``accepted == False`` —
    unlabeled samples are skipped in that mode.
    """
    data_root = Path(data_root)
    if data_root.is_dir():
        files = sorted(data_root.glob("*.jsonl"))
    elif data_root.is_file():
        files = [data_root]
    else:
        raise FileNotFoundError(f"JSONL dataset path not found: {data_root}")

    yielded = 0
    skipped = 0
    for path in files:
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Bad JSON at %s:%d — skipped", path, line_no)
                    skipped += 1
                    continue
                if not all(k in row for k in ("paper_id", "full_text", "full_review")):
                    logger.warning("Missing keys at %s:%d — skipped", path, line_no)
                    skipped += 1
                    continue
                row.setdefault("metadata", {})
                if only_rejected and row["metadata"].get("accepted") is not False:
                    skipped += 1
                    continue
                if require_reviews and not str(row["full_review"]).strip():
                    skipped += 1
                    continue
                if not row.get("reviews"):
                    # Pre-converted datasets may only carry the legacy blob;
                    # the mining stage needs per-reviewer blocks.
                    from vera.data.loader import split_full_review

                    row["reviews"] = split_full_review(row["full_review"])
                yielded += 1
                yield row

    logger.info("JSONL loading complete: %d samples yielded, %d skipped", yielded, skipped)
