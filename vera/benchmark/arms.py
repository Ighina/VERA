"""
The benchmark arms: the four systems PAPER_PLAN §4 compares.

    zeroshot     the LLM is asked to find errors with no guiding categories
    paperaudit   guided by the eight PaperAudit-Bench corruption types
    spot         guided by the six SPOT error categories
    induced      guided by the taxonomy induced from the TRAINING papers

An arm is *only* a choice of taxonomy.  Everything else — the paper text, the
error definition, the output schema, the model, the decoding parameters — is
held fixed, and the taxonomy-free arm reuses the same prompt skeleton as the
guided ones (:mod:`vera.wild.prompts`), so the difference between arms is the
guidance and nothing else.  That is what makes the comparison a comparison.

This route is deliberately separate from the corpus stages:

- it writes ``output/benchmark/predictions.jsonl``, never the ``mine`` pool, so
  the reviewer reference can never be contaminated by a system being scored
  against it;
- it runs on the held-out test papers only, read from the frozen split;
- every record carries its arm in ``variant`` (and in ``source_id``, which puts
  the arm in the resume key), so two arms of the same model are distinguishable
  in storage, in the resume ledger, and in the matcher's stream key.  Without
  that, running a second arm would be silently skipped as already done.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

from vera.providers.base import BaseProvider
from vera.wild import prompts
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

ZEROSHOT = "zeroshot"

# (paper_id, "bench", arm, extractor) — the existing 4-tuple ledger, with the
# arm in the slot the corpus stages use for the reviewer.
WorkUnit = Tuple[str, str, str, str]


@dataclass
class Arm:
    """One system under comparison."""

    arm_id: str
    taxonomy: List[Dict[str, Any]] = field(default_factory=list)
    taxonomy_path: str = ""
    label: str = ""

    @property
    def is_zeroshot(self) -> bool:
        return not self.taxonomy

    def system_prompt(self) -> str:
        if self.is_zeroshot:
            return prompts.build_wild_verification_system_prompt()
        return prompts.build_guided_verification_system_prompt(self.taxonomy)

    def describe(self) -> Dict[str, Any]:
        return {
            "arm_id": self.arm_id,
            "label": self.label or self.arm_id,
            "taxonomy_path": self.taxonomy_path,
            "n_modules": len(self.taxonomy),
            "module_ids": [m["id"] for m in self.taxonomy],
        }


def build_arms(
    specs: Sequence[str],
    *,
    induced_path: Optional[str | Path] = None,
) -> List[Arm]:
    """Resolve arm specs into :class:`Arm` objects.

    A spec is ``zeroshot``, a taxonomy short name or path, or ``induced`` —
    which resolves to the taxonomy produced by the induction stage, and is
    refused when that file does not exist rather than silently skipped: the
    proposed system missing from the comparison is exactly the failure that
    must not pass unnoticed.
    """
    from vera.taxonomy import load as load_taxonomy_spec

    arms: List[Arm] = []
    for spec in specs:
        if spec == ZEROSHOT:
            arms.append(Arm(arm_id=ZEROSHOT, label="Zero-shot (no taxonomy)"))
            continue
        if spec == "induced":
            path = Path(induced_path or "")
            if not path.is_file():
                raise FileNotFoundError(
                    f"The 'induced' arm needs the induced taxonomy at {path}. "
                    f"Run: python run.py induce --split-role train"
                )
            from vera.pipeline.extractor import load_taxonomy

            arms.append(Arm(
                arm_id="induced", taxonomy=load_taxonomy(path),
                taxonomy_path=str(path), label="Induced taxonomy (ours)",
            ))
            continue
        name, modules = load_taxonomy_spec(spec)
        arms.append(Arm(
            arm_id=name, taxonomy=modules,
            taxonomy_path=str(spec), label=f"{name} taxonomy",
        ))
    return arms


def run_arms(
    samples: Sequence[Dict[str, Any]],
    arms: Sequence[Arm],
    providers: Sequence[BaseProvider],
    *,
    done: Optional[Set[WorkUnit]] = None,
    on_unit: Optional[Callable[[WorkUnit, List[ErrorRecord]], None]] = None,
    concurrency: int = 1,
    paper_text_fn: Optional[Callable[[Dict[str, Any]], Tuple[str, Dict[str, Any]]]] = None,
) -> List[ErrorRecord]:
    """Run every (arm x model) over every test paper.

    One call per (paper, arm, model).  A failed call costs that cell only: the
    unit is left out of the ledger and a later resume retries it.
    """
    if not arms:
        raise ValueError("no arms to run")
    if not providers:
        raise ValueError("no providers to run the arms with")

    done = done or set()
    system_prompts = {arm.arm_id: arm.system_prompt() for arm in arms}
    out: List[ErrorRecord] = []
    lock = threading.Lock()
    n_done = 0

    logger.info(
        "Benchmark: %d test paper(s) x %d arm(s) %s x %d model(s) = %d call(s) max",
        len(samples), len(arms), [a.arm_id for a in arms], len(providers),
        len(samples) * len(arms) * len(providers),
    )

    def run_paper(sample: Dict[str, Any]) -> None:
        nonlocal n_done
        paper_id = sample["paper_id"]
        meta = sample.get("metadata", {}) or {}
        text, provenance = (
            paper_text_fn(sample) if paper_text_fn
            else (sample.get("full_text", "") or "", {})
        )
        if not text.strip():
            logger.warning("%s: no paper text — skipped", paper_id)
            return

        user_prompt = prompts.build_verification_user_prompt(
            text, paper_title=meta.get("title", "")
        )
        for arm in arms:
            for provider in providers:
                unit: WorkUnit = (paper_id, "bench", arm.arm_id, provider.name)
                if unit in done:
                    continue
                raw = provider.complete(
                    system_prompts[arm.arm_id], user_prompt,
                    context=f"{paper_id}/{arm.arm_id}",
                )
                records = prompts.parse_findings(
                    raw,
                    paper_id=paper_id,
                    source="paper",
                    source_id=arm.arm_id,
                    extractor=provider.name,
                    condition="bench",
                    metadata={
                        "paper_title": meta.get("title", ""),
                        "arm": arm.arm_id,
                        "taxonomy_path": arm.taxonomy_path,
                        **provenance,
                    },
                )
                # The arm is what distinguishes the systems; set it explicitly
                # rather than leaving it to be re-derived from source_id later.
                for record in records:
                    record.variant = arm.arm_id
                records = [r for r in records if r.is_error]
                with lock:
                    out.extend(records)
                    if on_unit:
                        on_unit(unit, records)

        with lock:
            n_done += 1
            if n_done % 10 == 0:
                logger.info("Benchmark progress: %d/%d papers; %d findings",
                            n_done, len(samples), len(out))

    if concurrency <= 1:
        for sample in samples:
            run_paper(sample)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = {pool.submit(run_paper, s): s for s in samples}
            for future in futures:
                try:
                    future.result()
                except Exception:
                    logger.exception("Paper %s failed", futures[future].get("paper_id", "?"))

    logger.info("Benchmark complete: %d finding(s)", len(out))
    return out
