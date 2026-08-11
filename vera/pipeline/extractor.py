"""
VERA pipeline.

Orchestrates:
1. Loading processed samples from a registered peer-review dataset
   (PeerRead, OpenReview, generic JSONL), filtered to rejected papers.
2. Running each (paper, review) pair through multiple LLM annotators.
   - ``annotate`` mode (main): per-module weak labeling — for every
     taxonomy module, check the review first, then ground in the paper.
   - ``extract`` mode (legacy): free-form error extraction.
3. Exporting per-provider results to JSONL (resumable across runs).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from vera.data.registry import load_dataset
from vera.providers.base import BaseProvider
from vera.providers.registry import create_provider, create_providers_from_env

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Taxonomy helpers
# ---------------------------------------------------------------------------


def load_taxonomy(path: str | Path) -> List[Dict[str, Any]]:
    """Load the error taxonomy (modules) from a YAML file.

    Supports both the v0 modular format (key ``modules``) and the legacy
    flat format (key ``taxonomy``).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Taxonomy file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    taxonomy = data.get("modules") or data.get("taxonomy") or []
    if not taxonomy:
        raise ValueError(f"No taxonomy modules in {path}")
    for cat in taxonomy:
        if "id" not in cat or "name" not in cat or "description" not in cat:
            raise ValueError(f"Taxonomy module missing id/name/description: {cat}")
    return taxonomy


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """Run multi-provider annotation across a peer-review dataset.

    Typical usage::

        pipeline = Pipeline(
            dataset="peerread",
            dataset_kwargs={"data_root": "data/PeerRead-master/data"},
            taxonomy_path="config/taxonomy_task_based.yaml",
            providers=["openai", "claude"],
        )
        rows = pipeline.run_annotation(max_samples=10)
        export_jsonl(rows, "output/annotations.jsonl")
    """

    def __init__(
        self,
        *,
        dataset: str = "peerread",
        dataset_kwargs: Optional[Dict[str, Any]] = None,
        taxonomy_path: str | Path = "config/taxonomy_task_based.yaml",
        providers: Optional[List[str]] = None,
        provider_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.dataset = dataset
        self.dataset_kwargs = dataset_kwargs or {}
        self.taxonomy = load_taxonomy(taxonomy_path)

        # Resolve providers: explicit names, else all with API keys set.
        # A name may carry a model spec, e.g. "openai:gpt-4o-mini" or
        # "mock:mock-a" — this makes each (provider, model) a distinct
        # annotator.
        if providers:
            self.providers: List[BaseProvider] = []
            for spec in providers:
                name, _, model = spec.partition(":")
                kwargs = dict(provider_kwargs or {})
                if model:
                    kwargs["model"] = model
                try:
                    self.providers.append(create_provider(name, **kwargs))
                except Exception as exc:
                    logger.warning("Could not create provider '%s': %s", spec, exc)
        else:
            pk = provider_kwargs or {}
            self.providers = create_providers_from_env(
                temperature=pk.get("temperature", 0.0),
                max_tokens=pk.get("max_tokens", 4096),
            )

        if not self.providers:
            raise RuntimeError(
                "No providers available. Set the appropriate API key "
                "environment variables (OPENAI_API_KEY, DEEPSEEK_API_KEY, "
                "GEMINI_API_KEY, ANTHROPIC_AUTH_TOKEN), or use --provider mock."
            )

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def load_samples(self, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        samples: List[Dict[str, Any]] = []
        for sample in load_dataset(self.dataset, **self.dataset_kwargs):
            samples.append(sample)
            if max_samples is not None and len(samples) >= max_samples:
                break
        return samples

    # ------------------------------------------------------------------
    # Annotation (main mode): per-module weak labels
    # ------------------------------------------------------------------

    def run_annotation(
        self,
        *,
        max_samples: Optional[int] = None,
        done: Optional[Set[Tuple[str, str]]] = None,
        on_rows=None,
    ) -> List[Dict[str, Any]]:
        """Annotate every paper with every provider; one row per
        paper × module × provider.

        Parameters
        ----------
        done:
            Set of (paper_id, provider) pairs already annotated in a
            previous run; these are skipped (resume support).
        on_rows:
            Optional callable(rows) invoked after each provider call —
            used for incremental writing to disk.
        """
        samples = self.load_samples(max_samples)
        total = len(samples)
        done = done or set()
        logger.info(
            "Annotating %d papers × %d provider(s) × %d modules",
            total, len(self.providers), len(self.taxonomy),
        )

        all_rows: List[Dict[str, Any]] = []
        for idx, sample in enumerate(samples):
            paper_id = sample["paper_id"]
            for provider in self.providers:
                if (paper_id, provider.name) in done:
                    continue
                logger.debug("Annotating %s with %s (%d/%d)", paper_id, provider.name, idx + 1, total)
                annotations = provider.annotate(
                    paper_id=paper_id,
                    paper_text=sample["full_text"],
                    review_text=sample["full_review"],
                    taxonomy=self.taxonomy,
                )
                rows = [self._enrich(asdict(a), sample) for a in annotations]
                all_rows.extend(rows)
                if on_rows:
                    on_rows(rows)

            if (idx + 1) % 10 == 0:
                logger.info("Progress: %d/%d papers; %d annotation rows", idx + 1, total, len(all_rows))

        logger.info("Annotation complete: %d rows over %d papers", len(all_rows), total)
        return all_rows

    # ------------------------------------------------------------------
    # Extraction (legacy mode): free-form findings
    # ------------------------------------------------------------------

    def run_extraction(self, *, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
        samples = self.load_samples(max_samples)
        total = len(samples)
        logger.info("Extracting from %d papers with %d provider(s)", total, len(self.providers))

        all_errors: List[Dict[str, Any]] = []
        for idx, sample in enumerate(samples):
            for provider in self.providers:
                errors = provider.extract_errors(
                    paper_id=sample["paper_id"],
                    paper_text=sample["full_text"],
                    review_text=sample["full_review"],
                    taxonomy=self.taxonomy,
                )
                all_errors.extend(self._enrich(asdict(e), sample) for e in errors)
            if (idx + 1) % 10 == 0:
                logger.info("Progress: %d/%d papers; %d errors", idx + 1, total, len(all_errors))

        logger.info("Extraction complete: %d errors over %d papers", len(all_errors), total)
        return all_errors

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    @staticmethod
    def _enrich(row: Dict[str, Any], sample: Dict[str, Any]) -> Dict[str, Any]:
        """Add source-paper metadata to an annotation/error row."""
        meta = sample.get("metadata", {})
        return {
            **row,
            "paper_title": meta.get("title", ""),
            "paper_conference": meta.get("conference", ""),
            "paper_year": meta.get("year"),
            "paper_accepted": meta.get("accepted"),
            "num_reviews": meta.get("num_reviews", 0),
        }


# Backwards-compatible alias (older scripts imported ErrorExtractionPipeline)
ErrorExtractionPipeline = Pipeline


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------


def export_jsonl(rows: List[Dict[str, Any]], output_path: str | Path) -> Path:
    """Write rows to JSONL plus a sibling .meta.json summary."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    jsonl_path = output_path.with_suffix(".jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    logger.info("Exported %d rows to %s", len(rows), jsonl_path)

    meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "total_rows": len(rows),
        "unique_papers": len({r.get("paper_id") for r in rows}),
        "providers": sorted({r["provider"] for r in rows if "provider" in r}),
    }
    meta_path = output_path.with_suffix(".meta.json")
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    return jsonl_path


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Read a JSONL file into a list of dicts (missing file → empty list)."""
    path = Path(path)
    if not path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(rows: List[Dict[str, Any]], path: str | Path) -> None:
    """Append rows to a JSONL file (creating parents as needed)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
