"""
Extraction pipeline for the three "in the wild" conditions.

- ``mine``   — one LLM call per (paper, reviewer, extractor): what errors did
               *this reviewer* report?  Reviewer isolation is what makes
               reviewer-vs-reviewer coverage (§E1) measurable.
- ``wild``   — one call per (paper, extractor): the model sees the paper only.
- ``guided`` — one call per (paper, extractor): the paper plus a baseline
               taxonomy, same output schema, so W and G are comparable.

All three append :class:`~vera.wild.schema.ErrorRecord` rows to a single
``errors.jsonl``.  Resume is driven by a separate ledger of completed *work
units* (``errors.units.jsonl``) rather than by the records themselves: a unit
that legitimately found zero errors is a meaningful outcome and must not look
like unfinished work.
"""

from __future__ import annotations

import json
import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from vera.data.registry import load_dataset
from vera.providers.base import BaseProvider
from vera.wild import prompts
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

# A work unit is (paper_id, condition, source_id, extractor) — one LLM call.
WorkUnit = Tuple[str, str, str, str]

# Callback invoked once per completed work unit, with the records it produced
# (possibly none).  See :func:`make_writer`.
OnUnit = Callable[[WorkUnit, List[ErrorRecord]], None]


def _paper_context(sample: Dict[str, Any]) -> Dict[str, Any]:
    meta = sample.get("metadata", {}) or {}
    return {
        "paper_title": meta.get("title", ""),
        "paper_conference": meta.get("conference", ""),
        "paper_year": meta.get("year"),
        "paper_accepted": meta.get("accepted"),
    }


def _abstract_of(sample: Dict[str, Any], *, limit: int = 2500) -> str:
    """Best-effort abstract for the mining prompt's context block."""
    text = sample.get("full_text", "") or ""
    lowered = text.lower()
    idx = lowered.find("abstract")
    if idx != -1:
        text = text[idx:]
    return text[:limit].strip()


def _map_papers(
    samples: List[Dict[str, Any]],
    fn: Callable[[Dict[str, Any]], None],
    concurrency: int,
) -> None:
    """Apply ``fn`` to every sample, optionally over a thread pool.

    Papers are independent, so this is the natural axis to parallelise: a
    corpus run is otherwise one blocking HTTP call at a time.  A paper that
    raises is logged and skipped rather than killing the run — same rule as
    a failed provider call, and the ledger simply never records its units,
    so a later resume picks them up.
    """
    if concurrency <= 1:
        for sample in samples:
            fn(sample)
        return

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = {pool.submit(fn, s): s for s in samples}
        for future in as_completed(futures):
            try:
                future.result()
            except Exception:
                logger.exception(
                    "Paper %s failed", futures[future].get("paper_id", "?")
                )


class WildPipeline:
    """Run mining and/or verification over a peer-review dataset."""

    def __init__(
        self,
        *,
        dataset: str = "peerread",
        dataset_kwargs: Optional[Dict[str, Any]] = None,
        providers: Optional[List[BaseProvider]] = None,
        taxonomy: Optional[List[Dict[str, Any]]] = None,
        paper_text_fn: Optional[Callable[[Dict[str, Any]], Tuple[str, Dict[str, Any]]]] = None,
    ):
        self.dataset = dataset
        self.dataset_kwargs = dataset_kwargs or {}
        self.providers = providers or []
        self.taxonomy = taxonomy or []
        # Hook returning (text, provenance) for a sample.  Default: the text the
        # loader cached, which for OpenReview is the *current* revision — see
        # :mod:`vera.data.versions` for why that is usually the wrong document.
        self.paper_text_fn = paper_text_fn
        if not self.providers:
            raise RuntimeError("WildPipeline needs at least one provider")

    def _paper_text(self, sample: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
        if self.paper_text_fn is None:
            return sample.get("full_text", "") or "", {}
        try:
            return self.paper_text_fn(sample)
        except Exception:
            logger.exception(
                "%s: version-aware text failed — falling back to the cached text",
                sample.get("paper_id", "?"),
            )
            return sample.get("full_text", "") or "", {"paper_version_error": True}

    # ------------------------------------------------------------------

    def load_samples(self, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for sample in load_dataset(self.dataset, **self.dataset_kwargs):
            samples.append(sample)
            if max_samples is not None and len(samples) >= max_samples:
                break
        return samples

    # ------------------------------------------------------------------
    # Condition 1: mine errors from each review separately
    # ------------------------------------------------------------------

    def run_mining(
        self,
        *,
        max_samples: Optional[int] = None,
        done: Optional[Set[WorkUnit]] = None,
        on_unit: Optional[OnUnit] = None,
        max_reviews_per_paper: Optional[int] = None,
        concurrency: int = 1,
    ) -> List[ErrorRecord]:
        samples = self.load_samples(max_samples)
        done = done or set()
        out: List[ErrorRecord] = []

        system_prompt = prompts.build_mining_system_prompt()
        logger.info(
            "Mining %d papers x %d extractor(s) (concurrency=%d)",
            len(samples), len(self.providers), concurrency,
        )

        # Guards the shared record list, the on_unit callback (which appends to
        # two files) and the progress counter.
        lock = threading.Lock()
        n_done = 0

        def mine_paper(sample: Dict[str, Any]) -> None:
            nonlocal n_done
            paper_id = sample["paper_id"]
            reviews = sample.get("reviews") or []
            if not reviews:
                logger.warning("%s: no per-reviewer blocks — skipped", paper_id)
                return
            capped = reviews[:max_reviews_per_paper] if max_reviews_per_paper else reviews

            ctx = _paper_context(sample)
            abstract = _abstract_of(sample)

            for review in capped:
                reviewer_id = str(review.get("reviewer_id") or "R?")
                user_prompt = prompts.build_mining_user_prompt(
                    review.get("text", ""),
                    paper_title=ctx["paper_title"],
                    paper_abstract=abstract,
                )
                for provider in self.providers:
                    unit: WorkUnit = (paper_id, "mine", reviewer_id, provider.name)
                    if unit in done:
                        continue
                    raw = provider.complete(
                        system_prompt, user_prompt, context=f"{paper_id}/{reviewer_id}"
                    )
                    records = prompts.parse_findings(
                        raw,
                        paper_id=paper_id,
                        source="review",
                        source_id=reviewer_id,
                        extractor=provider.name,
                        condition="mine",
                        metadata={**ctx, "num_reviews": len(reviews)},
                    )
                    with lock:
                        out.extend(records)
                        if on_unit:
                            on_unit(unit, records)

            with lock:
                n_done += 1
                if n_done % 10 == 0:
                    logger.info("Mining progress: %d/%d papers; %d records",
                                n_done, len(samples), len(out))

        _map_papers(samples, mine_paper, concurrency)
        logger.info("Mining complete: %d records", len(out))
        return out

    # ------------------------------------------------------------------
    # Conditions 2 & 3: verify the paper, with or without a taxonomy
    # ------------------------------------------------------------------

    def run_verification(
        self,
        *,
        condition: str = "wild",
        max_samples: Optional[int] = None,
        done: Optional[Set[WorkUnit]] = None,
        on_unit: Optional[OnUnit] = None,
        concurrency: int = 1,
    ) -> List[ErrorRecord]:
        if condition not in ("wild", "guided"):
            raise ValueError(f"condition must be 'wild' or 'guided', got {condition!r}")
        if condition == "guided" and not self.taxonomy:
            raise ValueError("the 'guided' condition requires a taxonomy")

        samples = self.load_samples(max_samples)
        done = done or set()
        out: List[ErrorRecord] = []

        system_prompt = (
            prompts.build_wild_verification_system_prompt()
            if condition == "wild"
            else prompts.build_guided_verification_system_prompt(self.taxonomy)
        )
        logger.info(
            "Verifying (%s) %d papers x %d extractor(s) (concurrency=%d)",
            condition, len(samples), len(self.providers), concurrency,
        )

        lock = threading.Lock()
        n_done = 0

        def verify_paper(sample: Dict[str, Any]) -> None:
            nonlocal n_done
            paper_id = sample["paper_id"]
            ctx = _paper_context(sample)
            paper_text, provenance = self._paper_text(sample)
            ctx.update(provenance)
            if not paper_text.strip():
                logger.warning("%s: no paper text — skipped", paper_id)
                return
            user_prompt = prompts.build_verification_user_prompt(
                paper_text, paper_title=ctx["paper_title"]
            )
            # The revision the model read is part of the unit's identity: the
            # same paper at two revisions is two different documents, and
            # without this a version A/B would be skipped wholesale by resume
            # and its records would be indistinguishable in storage.
            # "paper" is kept for unversioned runs so existing ledgers resume.
            version = str(provenance.get("paper_version") or "")
            source_id = f"paper@{version}" if version else "paper"

            for provider in self.providers:
                unit: WorkUnit = (paper_id, condition, source_id, provider.name)
                if unit in done:
                    continue
                raw = provider.complete(system_prompt, user_prompt, context=paper_id)
                records = prompts.parse_findings(
                    raw,
                    paper_id=paper_id,
                    source="paper",
                    source_id=source_id,
                    extractor=provider.name,
                    condition=condition,
                    metadata=ctx,
                )
                for record in records:
                    record.variant = version
                # The verification conditions ask only for errors; a stray
                # non-error objection is dropped rather than silently counted.
                dropped = [r for r in records if not r.is_error]
                if dropped:
                    logger.debug(
                        "%s/%s: dropped %d non-error item(s) from a %s run",
                        paper_id, provider.name, len(dropped), condition,
                    )
                records = [r for r in records if r.is_error]
                with lock:
                    out.extend(records)
                    if on_unit:
                        on_unit(unit, records)

            with lock:
                n_done += 1
                if n_done % 10 == 0:
                    logger.info("Verification progress: %d/%d papers; %d records",
                                n_done, len(samples), len(out))

        _map_papers(samples, verify_paper, concurrency)
        logger.info("Verification (%s) complete: %d records", condition, len(out))
        return out


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------


def append_records(records: Iterable[ErrorRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def read_records(path: str | Path) -> List[ErrorRecord]:
    path = Path(path)
    if not path.is_file():
        return []
    records: List[ErrorRecord] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(ErrorRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, TypeError):
                logger.warning("Bad record at %s:%d — skipped", path, line_no)
    return records


def ledger_path_for(errors_path: str | Path) -> Path:
    """Path of the completed-work-unit ledger beside an ``errors.jsonl``."""
    errors_path = Path(errors_path)
    return errors_path.with_suffix(".units.jsonl")


def read_units(path: str | Path) -> Set[WorkUnit]:
    """Load the ledger of completed work units, for resume."""
    path = Path(path)
    if not path.is_file():
        return set()
    units: Set[WorkUnit] = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                units.add((row["paper_id"], row["condition"], row["source_id"], row["extractor"]))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
    return units


def make_writer(errors_path: str | Path) -> OnUnit:
    """Return an ``on_unit`` callback writing records and the unit ledger.

    Records go to ``errors_path``; every completed unit — including units that
    found nothing — goes to the sibling ledger, which is what resume reads.
    """
    errors_path = Path(errors_path)
    ledger = ledger_path_for(errors_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)

    def on_unit(unit: WorkUnit, records: List[ErrorRecord]) -> None:
        if records:
            append_records(records, errors_path)
        paper_id, condition, source_id, extractor = unit
        with open(ledger, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "paper_id": paper_id,
                "condition": condition,
                "source_id": source_id,
                "extractor": extractor,
                "num_records": len(records),
            }, ensure_ascii=False) + "\n")

    return on_unit
