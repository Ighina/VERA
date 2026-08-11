#!/usr/bin/env python3
"""
VERA — scientific paper verification in the wild.

Main line of work (REVISED_PLAN.md): recover the error space from peer reviews
of unaccepted papers instead of pre-declaring it, then induce a taxonomy from
what was observed and measure what pre-defined taxonomies miss.

  audit             Audit ONE paper (PDF/text/LaTeX) against a taxonomy with
                    one or more models. Standalone: needs no dataset.
  mine              Extract reported errors from each review separately.
  verify            LLM verification of the paper: --condition wild (no
                    taxonomy) or guided (with a baseline taxonomy).
  reference         Aggregate 'mine' into the reviewer reference: de-duplicate
                    across mining models, then across reviewers.
  evaluate          Score every LLM verifier against that reference, plus a
                    leave-one-reviewer-out human baseline.
  versions          Resolve which PDF revision the reviewers actually read
                    (OpenReview), and how often they disagreed.
  coverage          Align the free-text error sets; reviewer↔reviewer,
                    LLM↔reviewer and LLM↔LLM coverage (E1, E2).
  cluster           Induce a taxonomy by embedding-based clustering.
  induce            Induce a taxonomy by LLM judge (induce → merge → assign).
  compare-clusters  Score the two induced partitions against each other.
  map-baseline      Map observed errors onto a pre-defined taxonomy: outside
                    rate, dead modules, granularity mismatch (E4).
  precision-sample  Draw the stratified sample for human annotation (E3).
  wild              mine → verify(wild) → verify(guided) → coverage →
                    cluster → induce → compare-clusters → map-baseline.

Baseline arm (PLAN.md), retained for comparison:

  annotate   Per-module weak labeling against the chosen --taxonomy.
  aggregate  Majority-vote those labels; inter-annotator agreement.
  analyze    Initial analysis (report.md + CSV tables).
  all        annotate → aggregate → analyze.
  extract    Legacy free-form error extraction.

Usage::

    # Audit one paper with three models against the PaperAudit taxonomy
    python run.py audit --paper paper.pdf --taxonomy paperaudit \
        --provider claude --provider openai --provider gemini

    # Offline smoke test of the whole in-the-wild pipeline (no API keys)
    python run.py wild --provider mock:a --provider mock:b --max-samples 5

    # Real run: mine 200 papers with three models, then verify and compare
    python run.py mine   --provider openai --provider claude --provider gemini --max-samples 200
    python run.py verify --condition wild   --provider openai --provider claude
    python run.py verify --condition guided --provider openai --provider claude
    python run.py coverage --matcher embedding

    # Induce a taxonomy both ways and compare
    python run.py cluster --algorithm kmeans --k-range 4:30
    python run.py induce  --provider claude
    python run.py compare-clusters

    # What does the pre-defined taxonomy miss?
    python run.py map-baseline --provider claude
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger("vera")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VERA - paper verification in the wild")
    p.add_argument("command", nargs="?", default="wild",
                   choices=[
                       # standalone audit of a single paper
                       "audit",
                       # the benchmark route (PAPER_PLAN)
                       "split", "benchmark", "score",
                       # reference-validity estimation (OPENAI_NEW_METRICS_PLAN)
                       "candidates", "estimate",
                       # in-the-wild line (REVISED_PLAN.md)
                       "mine", "verify", "reference", "evaluate", "coverage",
                       "cluster", "induce", "compare-clusters", "map-baseline",
                       "precision-sample", "versions", "wild",
                       # taxonomy baseline line (PLAN.md)
                       "annotate", "aggregate", "analyze", "all", "extract",
                   ],
                   help="Pipeline stage to run (default: wild)")

    # Data
    g = p.add_argument_group("data")
    g.add_argument("--dataset", default="peerread",
                   help="Registered dataset: peerread, openreview, jsonl (default: peerread)")
    g.add_argument("--data-root", default="data/PeerRead-master/data",
                   help="Path to the dataset on disk (peerread/jsonl datasets)")
    g.add_argument("--venues", nargs="*", default=None,
                   help="OpenReview venue ids, e.g. ICLR.cc/2024/Conference")
    g.add_argument("--splits", nargs="*", default=None,
                   help="PeerRead splits subset, e.g. --splits train dev")
    g.add_argument("--conferences", nargs="*", default=None,
                   help="PeerRead conference subset, e.g. --conferences iclr_2017")
    g.add_argument("--include-accepted", action="store_true",
                   help="Also process accepted/unlabelled papers (default: rejected only)")
    g.add_argument("--taxonomy", default="task_based",
                   help="Error taxonomy: a path, or the short name of a "
                        "config/taxonomy_<name>.yaml (task_based, paperaudit, spot)")

    # Providers
    g = p.add_argument_group("providers")
    g.add_argument("--provider", action="append", dest="providers",
                   help="Provider name (repeatable). Default: all with API keys set.")
    g.add_argument("--model", help="Override the default model for every provider")
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--max-tokens", type=int, default=8192,
                   help="Max output tokens per API call (default 8192)")
    g.add_argument("--max-paper-chars", type=int, default=None,
                   help="Truncate paper text to this many characters")
    g.add_argument("--max-review-chars", type=int, default=None,
                   help="Truncate review text to this many characters")

    # Pipeline
    g = p.add_argument_group("pipeline")
    g.add_argument("--max-samples", type=int, default=None,
                   help="Limit number of papers processed (useful for testing)")
    g.add_argument("--no-resume", action="store_true",
                   help="Ignore existing annotations and start fresh")
    g.add_argument("--concurrency", type=int, default=1,
                   help="mine/verify: papers processed in parallel (default 1). "
                        "Each worker issues one call per provider, so peak "
                        "in-flight requests is --concurrency x #providers. "
                        "audit: the models are always queried in parallel; a "
                        "value >1 caps how many at once.")
    g.add_argument("--output-dir", default="output",
                   help="Directory for derived analysis outputs (default: output/). "
                        "Safe to delete: nothing here costs API calls to rebuild.")
    g.add_argument("--data-dir", default="data/VERA",
                   help="The dataset itself (default: data/VERA/): error.jsonl "
                        "(mined reviewer errors), zeroshot_error.jsonl "
                        "(taxonomy-free LLM findings), and their resume ledgers.")

    # Standalone audit of one paper
    g = p.add_argument_group("audit")
    g.add_argument("--paper",
                   help="audit: path to the paper — a PDF, a .txt/.md/.tex file, "
                        "a directory of PDFs (audited one by one), or a LaTeX "
                        "source directory (read as one paper)")
    g.add_argument("--paper-id", default=None,
                   help="audit: id used for the output directory (default: the filename)")
    g.add_argument("--paper-title", default=None,
                   help="audit: paper title (default: inferred from the text)")
    g.add_argument("--no-consensus", action="store_true",
                   help="audit: skip cross-model alignment of the findings")

    # Paper versions (OpenReview)
    g = p.add_argument_group("paper version")
    g.add_argument("--paper-version", default="earliest_review",
                   choices=["earliest_review", "latest_review", "submission", "current"],
                   help="Which revision the verifiers read (openreview only). "
                        "earliest_review (default) = the last revision at or "
                        "before the FIRST review, i.e. the version every "
                        "reviewer certainly saw; current = today's PDF.")
    g.add_argument("--keep-pdfs", default=None, metavar="DIR",
                   help="Keep the downloaded revision PDFs in DIR "
                        "(default: written to a temp file and deleted)")
    g.add_argument("--no-text-cache", action="store_true",
                   help="Do not cache extracted paper text either (forces a "
                        "re-download of every PDF on each run)")
    g.add_argument("--version-cache", default="data/openreview_versions",
                   help="Cache of revision metadata and extracted text")

    # In-the-wild stages
    g = p.add_argument_group("in the wild")
    g.add_argument("--condition", default="wild", choices=["wild", "guided"],
                   help="verify: taxonomy-free (wild) or taxonomy-guided (guided)")
    g.add_argument("--judge-provider", default=None,
                   help="Provider used for judging tasks (matching, induction, "
                        "cluster naming, baseline mapping). Default: the first --provider.")
    g.add_argument("--max-reviews", type=int, default=None,
                   help="mine: cap the number of reviews used per paper")
    g.add_argument("--conditions", nargs="*", default=None,
                   help="Restrict the error pool to these conditions "
                        "(mine wild guided). Default: all present.")
    g.add_argument("--unit", default="mention", choices=["mention", "distinct"],
                   help="Cluster individual reports (mention) or one representative "
                        "per aligned distinct error (distinct; needs 'coverage' first)")

    # Benchmark route (PAPER_PLAN §3-§5)
    g = p.add_argument_group("benchmark")
    g.add_argument("--arm", action="append", dest="arms",
                   help="Benchmark arm (repeatable): zeroshot, a taxonomy short "
                        "name (paperaudit, spot, task_based), a taxonomy path, or "
                        "'induced'. Default: zeroshot paperaudit spot induced")
    g.add_argument("--test-ratio", type=float, default=0.3,
                   help="split: share of papers held out (default 0.3)")
    g.add_argument("--induction-sample", type=int, default=200,
                   help="split: train papers sampled for taxonomy induction "
                        "(default 200; 0 = all of train)")
    g.add_argument("--reseed", action="store_true",
                   help="split: overwrite an existing split. This invalidates "
                        "every result already computed against it.")
    g.add_argument("--split-role", default=None,
                   choices=["train", "test", "induction", "all"],
                   help="Restrict a stage to one side of the split. Induction "
                        "must use train/induction; the test set is held out.")
    g.add_argument("--mode", default="reference", choices=["reference", "gold"],
                   help="score: against the mined reviewer reference (recall, "
                        "novelty) or the manually verified gold (P/R/F1)")
    g.add_argument("--gold", default=None,
                   help="score --mode gold: path to the verified gold JSONL "
                        "(default: output/benchmark/gold.jsonl)")
    g.add_argument("--bootstrap", type=int, default=1000,
                   help="score: cluster-bootstrap draws over papers (0 = off)")
    g.add_argument("--alpha", type=float, default=0.05,
                   help="score: 1-alpha confidence intervals (default 0.05)")
    g.add_argument("--lca-draws", type=int, default=4000,
                   help="estimate: Gibbs draws kept per LCA variant (default 4000)")
    g.add_argument("--lca-burn-in", type=int, default=1000,
                   help="estimate: Gibbs burn-in (default 1000)")
    g.add_argument("--no-lca", action="store_true",
                   help="estimate: capture-recapture only, skip the latent-class model")
    g.add_argument("--proposed-arm", default="induced",
                   help="score: the arm every other arm is compared against")
    g.add_argument("--restrict-papers", default=None, metavar="JSON",
                   help="score --mode gold: JSON list of the papers that were "
                        "annotated exhaustively (written by tools/gold_from_csv.py). "
                        "Scoring beyond them counts every unread candidate as a "
                        "false positive.")
    g.add_argument("--no-per-model", action="store_true",
                   help="score: skip the per-(arm, model) breakdown. It re-matches "
                        "each model separately, so with the llm matcher it costs "
                        "one extra pass per model over every test paper.")
    g.add_argument("--no-wild-zeroshot", action="store_true",
                   help="score: do NOT reuse the taxonomy-free corpus findings "
                        "(data/VERA/zeroshot_error.jsonl) as the zero-shot arm")

    # Reference & evaluation
    g = p.add_argument_group("reference & evaluation")
    g.add_argument("--reference-agreement", default="majority",
                   choices=["union", "majority", "all"],
                   help="reference: how many mining models must report an item "
                        "for it to count as something the reviewer said "
                        "(default: majority; with 2 models that means both)")
    g.add_argument("--prefetch", action="store_true",
                   help="versions: also download and extract each resolved "
                        "revision (warms the text cache)")

    # Alignment
    g = p.add_argument_group("alignment")
    g.add_argument("--matcher", default="embedding", choices=["embedding", "llm"],
                   help="Backend deciding whether two reported errors are the same")
    g.add_argument("--match-threshold", type=float, default=0.72,
                   help="Embedding matcher: cosine similarity for 'same' (default 0.72)")
    g.add_argument("--related-threshold", type=float, default=0.60,
                   help="Embedding matcher: cosine similarity for 'related' (default 0.60)")
    g.add_argument("--include-related", action="store_true",
                   help="Treat 'related' pairs as the same error when forming components")

    # Clustering
    g = p.add_argument_group("clustering")
    g.add_argument("--embedder", default="auto",
                   help="auto | sentence-transformers | openai | tfidf | hashing")
    g.add_argument("--embedder-model", default=None, help="Override the embedding model")
    g.add_argument("--algorithm", default="kmeans",
                   help="kmeans | agglomerative | agglomerative_cosine | "
                        "agglomerative_threshold | spectral | birch | dbscan | hdbscan")
    g.add_argument("--k", type=int, default=None,
                   help="Number of clusters (default: chosen from the sweep)")
    g.add_argument("--k-range", default="3:26",
                   help="Sweep range as MIN:MAX (default 3:26)")
    g.add_argument("--selection-criterion", default="silhouette",
                   choices=["silhouette", "calinski_harabasz", "davies_bouldin", "stability_ari"],
                   help="Criterion for picking k from the sweep (report the sweep too)")
    g.add_argument("--no-stability", action="store_true",
                   help="Skip the bootstrap stability estimate (faster)")
    g.add_argument("--no-cluster-labels", action="store_true",
                   help="Skip LLM naming of embedding clusters")
    g.add_argument("--induce-batch-size", type=int, default=40,
                   help="Errors per LLM induction batch (default 40)")
    g.add_argument("--seed", type=int, default=0, help="Random seed (default 0)")

    # Baseline mapping / precision
    g = p.add_argument_group("baseline & precision")
    g.add_argument("--baseline-taxonomy", action="append", dest="baseline_taxonomies",
                   help="Taxonomy YAML to test coverage of (repeatable; "
                        "default: the --taxonomy file)")
    g.add_argument("--precision-n", type=int, default=200,
                   help="Target size of the human-annotation sample (default 200)")

    p.add_argument("--verbose", "-v", action="store_true", help="Enable debug logging")
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


def _build_pipeline(args: argparse.Namespace):
    from vera.pipeline.extractor import Pipeline
    from vera.providers import prompts

    if args.max_paper_chars:
        prompts.MAX_PAPER_CHARS = args.max_paper_chars
    if args.max_review_chars:
        prompts.MAX_REVIEW_CHARS = args.max_review_chars

    dataset_kwargs: dict = {"only_rejected": not args.include_accepted}
    if args.dataset in ("peerread", "jsonl"):
        if not Path(args.data_root).exists():
            logger.error("Data root not found: %s", args.data_root)
            if args.dataset == "peerread":
                logger.error(
                    "Download PeerRead first: "
                    "curl -L -o data/peerread_master.zip "
                    "https://github.com/allenai/PeerRead/archive/master.zip && "
                    "unzip -q data/peerread_master.zip -d data/"
                )
            sys.exit(1)
        dataset_kwargs["data_root"] = args.data_root
        dataset_kwargs["splits"] = args.splits
        dataset_kwargs["conferences"] = args.conferences
    elif args.dataset == "openreview":
        dataset_kwargs["venues"] = args.venues
        dataset_kwargs["max_papers"] = args.max_samples

    provider_kwargs: dict = {
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
    }
    if args.model:
        provider_kwargs["model"] = args.model

    return Pipeline(
        dataset=args.dataset,
        dataset_kwargs=dataset_kwargs,
        taxonomy_path=args.taxonomy,
        providers=args.providers,
        provider_kwargs=provider_kwargs,
    )


def stage_annotate(args: argparse.Namespace) -> None:
    from vera.pipeline.extractor import append_jsonl, read_jsonl

    out = Path(args.output_dir)
    ann_path = out / "annotations.jsonl"

    done = set()
    if ann_path.is_file() and args.no_resume:
        backup = ann_path.with_suffix(".jsonl.bak")
        ann_path.replace(backup)
        logger.info("Existing annotations moved to %s", backup)
    elif ann_path.is_file():
        existing = read_jsonl(ann_path)
        done = {(r["paper_id"], r["provider"]) for r in existing}
        logger.info("Resuming: %d (paper, provider) pairs already annotated", len(done))

    pipeline = _build_pipeline(args)
    logger.info("Providers: %s", [p.name for p in pipeline.providers])

    pipeline.run_annotation(
        max_samples=args.max_samples,
        done=done,
        on_rows=lambda rows: append_jsonl(rows, ann_path),
    )
    total = len(read_jsonl(ann_path))
    print(f"annotate: {total} annotation rows in {ann_path}")


def stage_aggregate(args: argparse.Namespace) -> None:
    from vera.aggregate.aggregator import aggregate_weak_labels, compute_agreement
    from vera.pipeline.extractor import export_jsonl, read_jsonl

    out = Path(args.output_dir)
    annotations = read_jsonl(out / "annotations.jsonl")
    if not annotations:
        logger.error("No annotations found at %s — run 'annotate' first.", out / "annotations.jsonl")
        sys.exit(1)

    weak_labels = aggregate_weak_labels(annotations)
    export_jsonl(weak_labels, out / "weak_labels.jsonl")

    agreement = compute_agreement(annotations)
    agreement_path = out / "agreement.json"
    with open(agreement_path, "w", encoding="utf-8") as fh:
        json.dump(agreement, fh, indent=2, ensure_ascii=False)

    kappa = agreement.get("overall_fleiss_kappa")
    kappa_str = f"{kappa:.3f}" if isinstance(kappa, float) else "n/a"
    print(
        f"aggregate: {len(weak_labels)} weak labels in {out / 'weak_labels.jsonl'} "
        f"(overall Fleiss' kappa: {kappa_str})"
    )


def stage_analyze(args: argparse.Namespace) -> None:
    from vera.analysis.report import load_agreement, run_analysis
    from vera.pipeline.extractor import read_jsonl

    out = Path(args.output_dir)
    annotations = read_jsonl(out / "annotations.jsonl")
    weak_labels = read_jsonl(out / "weak_labels.jsonl")
    if not weak_labels:
        logger.error("No weak labels found at %s — run 'aggregate' first.", out / "weak_labels.jsonl")
        sys.exit(1)

    report_path = run_analysis(
        annotations=annotations,
        weak_labels=weak_labels,
        agreement=load_agreement(out / "agreement.json"),
        output_dir=out,
    )
    print(f"analyze: report written to {report_path}")


def stage_extract(args: argparse.Namespace) -> None:
    from vera.pipeline.extractor import export_jsonl

    pipeline = _build_pipeline(args)
    errors = pipeline.run_extraction(max_samples=args.max_samples)
    path = export_jsonl(errors, Path(args.output_dir) / "errors.jsonl")
    print(f"extract: {len(errors)} errors written to {path}")


# ---------------------------------------------------------------------------
# Standalone audit of one paper
# ---------------------------------------------------------------------------


def stage_audit(args: argparse.Namespace) -> None:
    from vera import taxonomy as taxonomies
    from vera.audit import prompts as audit_prompts
    from vera.audit import run_audit, write_audit
    from vera.data.document import load_documents

    if not args.paper:
        logger.error("audit needs a paper: --paper path/to/paper.pdf")
        sys.exit(1)
    if args.max_paper_chars:
        audit_prompts.MAX_PAPER_CHARS = args.max_paper_chars

    try:
        documents = load_documents(
            args.paper, paper_id=args.paper_id, title=args.paper_title
        )
        name, modules = taxonomies.load(args.taxonomy)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    providers = _create_providers(args)
    if not providers:
        logger.error(
            "No models available. Pass --provider (claude, openai, gemini, "
            "deepseek) with the matching API key set — ANTHROPIC_AUTH_TOKEN or "
            "ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, "
            "DEEPSEEK_API_KEY — or use --provider mock:a for an offline dry run."
        )
        sys.exit(1)

    for document in documents:
        result = run_audit(
            document,
            providers,
            modules,
            taxonomy_name=name,
            concurrency=args.concurrency if args.concurrency > 1 else None,
            consensus=not args.no_consensus,
            matcher_kind=args.matcher,
            match_threshold=args.match_threshold,
            related_threshold=args.related_threshold,
            judge_provider=_judge_provider(args) if args.matcher == "llm" else None,
            cache_dir=str(Path(args.output_dir) / "audit" / "cache"),
        )
        report = write_audit(result, args.output_dir, modules)
        corroborated = sum(1 for c in result.consensus if c.n_providers > 1)
        print(
            f"audit [{document.paper_id}]: {len(result.findings)} finding(s) from "
            f"{len(result.ok_providers)}/{len(providers)} model(s) against "
            f"'{name}'; {corroborated} corroborated by >1 model -> {report}"
        )


# ---------------------------------------------------------------------------
# In-the-wild stages (REVISED_PLAN.md)
# ---------------------------------------------------------------------------


def _wild_dir(args: argparse.Namespace) -> Path:
    path = Path(args.output_dir) / "wild"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _records_path(args: argparse.Namespace, condition: str) -> Path:
    """The dataset file for a condition (see :mod:`vera.paths`)."""
    from vera.paths import records_path

    return records_path(condition, args.data_dir)


def _errors_path(args: argparse.Namespace) -> Path:
    """The mined reviewer errors — the dataset's primary file."""
    return _records_path(args, "mine")


def _dataset_records(args: argparse.Namespace, conditions=None) -> list:
    """Pool the dataset files (mine + zeroshot + guided, whichever exist)."""
    from vera.paths import load_records

    return load_records(args.data_dir, conditions=conditions)


def _dump_json(obj, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    return path


def _create_providers(args: argparse.Namespace) -> list:
    """Instantiate the annotator providers named by --provider."""
    from vera.providers.registry import create_provider, create_providers_from_env

    kwargs = {"temperature": args.temperature, "max_tokens": args.max_tokens}
    if not args.providers:
        return create_providers_from_env(**kwargs)

    providers = []
    for spec in args.providers:
        name, _, model = spec.partition(":")
        extra = dict(kwargs)
        if model:
            extra["model"] = model
        if args.model:
            extra["model"] = args.model
        try:
            providers.append(create_provider(name, **extra))
        except Exception as exc:
            logger.warning("Could not create provider '%s': %s", spec, exc)
    return providers


def _judge_provider(args: argparse.Namespace):
    """The single provider used for judging tasks.

    Judging (alignment, induction, mapping) must be done by *one* model: using
    the ensemble would fold model disagreement into the measurement instead of
    leaving it measurable.
    """
    from vera.providers.registry import create_provider

    spec = args.judge_provider
    if spec:
        name, _, model = spec.partition(":")
        kwargs = {"temperature": args.temperature, "max_tokens": args.max_tokens}
        if model:
            kwargs["model"] = model
        return create_provider(name, **kwargs)

    providers = _create_providers(args)
    if not providers:
        logger.error("No provider available for the judging step "
                     "(pass --judge-provider or --provider).")
        sys.exit(1)
    logger.info("Judge provider: %s (override with --judge-provider)", providers[0].name)
    return providers[0]


def _wild_dataset_kwargs(args: argparse.Namespace) -> dict:
    dataset_kwargs: dict = {"only_rejected": not args.include_accepted}
    if args.dataset in ("peerread", "jsonl"):
        if not Path(args.data_root).exists():
            logger.error("Data root not found: %s", args.data_root)
            sys.exit(1)
        dataset_kwargs["data_root"] = args.data_root
        dataset_kwargs["splits"] = args.splits
        dataset_kwargs["conferences"] = args.conferences
    elif args.dataset == "openreview":
        dataset_kwargs["venues"] = args.venues
        dataset_kwargs["max_papers"] = args.max_samples
    return dataset_kwargs


def _paper_text_fn(args: argparse.Namespace):
    """Build the version-aware paper-text hook, or None to use the cached text.

    Only OpenReview has revisions; for every other dataset the cached text is
    the only text there is.
    """
    if args.dataset != "openreview" or args.paper_version == "current":
        if args.dataset == "openreview":
            logger.warning(
                "--paper-version current: verifying the PDF as it stands today, "
                "which for a rejected submission is usually a post-rebuttal "
                "revision the reviewers never read."
            )
        return None

    from vera.data.versions import OpenReviewVersions, forum_id_of, review_times_of

    versions = OpenReviewVersions(
        cache_dir=args.version_cache, text_cache=not args.no_text_cache
    )
    logger.info(
        "Paper version policy: %s (PDFs %s)",
        args.paper_version,
        f"kept in {args.keep_pdfs}" if args.keep_pdfs else "downloaded to temp files and deleted",
    )

    def paper_text(sample: dict):
        forum_id = forum_id_of(sample)
        text, info = versions.paper_text(
            forum_id,
            review_ids=[b.get("reviewer_id") for b in sample.get("reviews") or []],
            review_times=review_times_of(sample),
            policy=args.paper_version,
            keep_dir=args.keep_pdfs,
        )
        provenance = {
            "paper_version": info.label,
            "paper_version_resolved": info.resolved,
            "paper_revised_during_review": info.revised_during_review,
        }
        if not text.strip():
            logger.warning("%s: empty text for %s — using the cached text", forum_id, info.label)
            return sample.get("full_text", "") or "", provenance
        return text, provenance

    return paper_text


def _build_wild_pipeline(args: argparse.Namespace):
    from vera.pipeline.extractor import load_taxonomy
    from vera.wild import prompts as wild_prompts
    from vera.wild.pipeline import WildPipeline

    if args.max_paper_chars:
        wild_prompts.MAX_PAPER_CHARS = args.max_paper_chars
    if args.max_review_chars:
        wild_prompts.MAX_REVIEW_CHARS = args.max_review_chars

    providers = _create_providers(args)
    if not providers:
        logger.error(
            "No providers available. Set an API key (OPENAI_API_KEY, "
            "ANTHROPIC_AUTH_TOKEN, GEMINI_API_KEY, DEEPSEEK_API_KEY) or use "
            "--provider mock:a."
        )
        sys.exit(1)

    taxonomy = load_taxonomy(args.taxonomy) if Path(args.taxonomy).is_file() else []
    return WildPipeline(
        dataset=args.dataset,
        dataset_kwargs=_wild_dataset_kwargs(args),
        providers=providers,
        taxonomy=taxonomy,
        paper_text_fn=_paper_text_fn(args),
    )


def _load_pool(args: argparse.Namespace, *, errors_only: bool = True):
    """Load the error pool for the analysis stages, honouring --conditions/--unit.

    ``errors_only=False`` keeps the non-error objections mined from reviews:
    alignment and clustering want errors alone, but the error/non-error ratio
    is itself a reported quantity, so the coverage report needs both.
    """
    from vera.wild.pipeline import read_records

    records = _dataset_records(args)
    if errors_only:
        records = [r for r in records if r.is_error]
    if not records:
        logger.error("No errors found at %s — run 'mine' and/or 'verify' first.",
                     _errors_path(args))
        sys.exit(1)

    if args.conditions:
        wanted = set(args.conditions)
        records = [r for r in records if r.condition in wanted]
        if not records:
            logger.error("No records left after filtering to conditions %s", sorted(wanted))
            sys.exit(1)

    # Inducing a taxonomy on papers that are later used to score the systems
    # guided by it is leakage; --split-role is how that is prevented.
    if args.split_role and args.split_role != "all":
        from vera.benchmark.split import filter_by_role

        split = _load_split(args)
        before = len(records)
        records = filter_by_role(records, split, args.split_role)
        logger.info("--split-role %s: %d of %d records kept",
                    args.split_role, len(records), before)
        if not records:
            logger.error("No records left in split role '%s'", args.split_role)
            sys.exit(1)

    if errors_only and args.unit == "distinct":
        records = _distinct_representatives(args, records)
    return records


def _distinct_representatives(args: argparse.Namespace, records: list) -> list:
    """One representative record per aligned distinct error.

    Clustering mentions rather than distinct errors would weight a category by
    how many streams happened to report it, not by how often it occurs.
    """
    components_path = _wild_dir(args) / "components.jsonl"
    if not components_path.is_file():
        logger.error("--unit distinct needs %s — run 'coverage' first.", components_path)
        sys.exit(1)

    by_id = {r.error_id: r for r in records}
    chosen: list = []
    seen: set = set()
    with open(components_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            members = [by_id[e] for e in json.loads(line)["error_ids"] if e in by_id]
            if not members:
                continue
            best = max(members, key=lambda r: r.confidence)
            chosen.append(best)
            seen.update(m.error_id for m in members)
    # Records absent from the components file (e.g. filtered out at alignment
    # time) are kept rather than silently dropped.
    chosen.extend(r for eid, r in by_id.items() if eid not in seen)
    logger.info("Clustering %d distinct errors (from %d mentions)", len(chosen), len(records))
    return chosen


def _k_range(spec: str):
    try:
        low, _, high = spec.partition(":")
        return range(int(low), int(high))
    except ValueError:
        logger.error("Bad --k-range %r; expected MIN:MAX", spec)
        sys.exit(1)


_wild_reset_done = False


def _wild_resume_units(args: argparse.Namespace, condition: str = "mine") -> set:
    """Completed work units for one condition, or a fresh start under --no-resume.

    The reset happens at most once per process, so that the combined ``wild``
    command does not wipe the mining output when it reaches ``verify``.
    """
    from vera.wild.pipeline import ledger_path_for, read_units

    global _wild_reset_done
    errors_path = _records_path(args, condition)
    ledger = ledger_path_for(errors_path)

    if args.no_resume and not _wild_reset_done:
        _wild_reset_done = True
        for path in (errors_path, ledger):
            if path.is_file():
                backup = path.with_suffix(path.suffix + ".bak")
                path.replace(backup)
                logger.info("Existing %s moved to %s", path.name, backup.name)
        return set()

    done = read_units(ledger)
    if done:
        logger.info("Resuming: %d work unit(s) already done", len(done))
    return done


def stage_mine(args: argparse.Namespace) -> None:
    from vera.wild.pipeline import make_writer

    errors_path = _records_path(args, "mine")
    done = _wild_resume_units(args, "mine")

    pipeline = _build_wild_pipeline(args)
    logger.info("Extractors: %s", [p.name for p in pipeline.providers])

    records = pipeline.run_mining(
        max_samples=args.max_samples,
        done=done,
        on_unit=make_writer(errors_path),
        max_reviews_per_paper=args.max_reviews,
        concurrency=args.concurrency,
    )
    n_errors = sum(1 for r in records if r.is_error)
    print(f"mine: {n_errors} errors + {len(records) - n_errors} non-error objections "
          f"appended to {errors_path}")


def stage_verify(args: argparse.Namespace) -> None:
    from vera.wild.pipeline import make_writer

    errors_path = _records_path(args, args.condition)
    done = _wild_resume_units(args, args.condition)

    pipeline = _build_wild_pipeline(args)
    if args.condition == "guided" and not pipeline.taxonomy:
        logger.error("--condition guided needs a taxonomy: %s not found", args.taxonomy)
        sys.exit(1)

    records = pipeline.run_verification(
        condition=args.condition,
        max_samples=args.max_samples,
        done=done,
        on_unit=make_writer(errors_path),
        concurrency=args.concurrency,
    )
    print(f"verify ({args.condition}): {len(records)} errors appended to {errors_path}")


def _matcher_for(args: argparse.Namespace):
    """The matcher used by coverage / reference / evaluate."""
    from vera.wild.matching import build_matcher

    embedder = None
    if args.matcher == "embedding":
        from vera.cluster.embeddings import get_embedder

        embedder = get_embedder(args.embedder, model=args.embedder_model)

    return build_matcher(
        args.matcher,
        provider=_judge_provider(args) if args.matcher == "llm" else None,
        embedder=embedder,
        threshold=args.match_threshold,
        related_threshold=args.related_threshold,
        cache_dir=str(_wild_dir(args) / "cache"),
    )


def _reference_path(args: argparse.Namespace) -> Path:
    return _wild_dir(args) / "reference.jsonl"


def stage_reference(args: argparse.Namespace) -> None:
    """Aggregate the mined records into the reviewer reference."""
    from vera.wild.pipeline import ledger_path_for, read_records, read_units
    from vera.wild.reference import build_reference

    records = _dataset_records(args, conditions=["mine"])
    mine = [r for r in records if r.condition == "mine"]
    if not mine:
        logger.error("No 'mine' records at %s — run 'mine' first.", _errors_path(args))
        sys.exit(1)

    matcher = _matcher_for(args)
    reference, report = build_reference(
        mine,
        matcher,
        agreement=args.reference_agreement,
        include_related=args.include_related,
        units=read_units(ledger_path_for(_records_path(args, "mine"))),
    )
    report["matcher"] = matcher.name

    path = _reference_path(args)
    with open(path, "w", encoding="utf-8") as fh:
        for entry in reference:
            fh.write(json.dumps(entry.to_dict(), ensure_ascii=False) + "\n")
    _dump_json(report, _wild_dir(args) / "reference_report.json")

    extraction = report.get("extraction", {})
    print(
        f"reference [{args.reference_agreement}]: {len(reference)} distinct "
        f"reviewer-reported errors from {len(mine)} mined records "
        f"(mean extractor support {extraction.get('mean_extractor_support_rate')}, "
        f"{extraction.get('single_extractor_rate')} single-model items) -> {path}"
    )


def stage_evaluate(args: argparse.Namespace) -> None:
    """Score the LLM verifiers against the reviewer reference."""
    from vera.wild.evaluate import VERIFICATION_CONDITIONS, evaluate, render_markdown
    from vera.wild.pipeline import read_records
    from vera.wild.reference import read_reference

    ref_path = _reference_path(args)
    if not ref_path.is_file():
        logger.error("No reference at %s — run 'reference' first.", ref_path)
        sys.exit(1)
    reference = read_reference(ref_path)

    records = _dataset_records(args)
    conditions = args.conditions or list(VERIFICATION_CONDITIONS)
    report = evaluate(
        reference,
        records,
        _matcher_for(args),
        include_related=args.include_related,
        conditions=[c for c in conditions if c != "mine"],
        mine_records=[r for r in records if r.condition == "mine"],
    )

    reference_report = {}
    rr_path = _wild_dir(args) / "reference_report.json"
    if rr_path.is_file():
        reference_report = json.loads(rr_path.read_text(encoding="utf-8"))

    path = _dump_json(report, _wild_dir(args) / "evaluation.json")
    md_path = _wild_dir(args) / "evaluation.md"
    md_path.write_text(render_markdown(report, reference_report), encoding="utf-8")

    if "error" in report:
        logger.error("%s", report["error"])
        sys.exit(1)
    best = max(
        report["per_stream"].items(), key=lambda kv: kv[1]["recall"] or 0, default=(None, {})
    )
    loo = report.get("leave_one_out") or {}
    print(
        f"evaluate: {report['n_reference_errors']} reference errors over "
        f"{report['n_papers']} papers; best stream {best[0]} recall "
        f"{best[1].get('recall')}; human reviewer (leave-one-out) "
        f"{loo.get('human_reviewer_recall')} -> {path} and {md_path}"
    )


def stage_versions(args: argparse.Namespace) -> None:
    """Resolve (and optionally prefetch) the reviewed revision of each paper."""
    from vera.data.registry import load_dataset
    from vera.data.versions import OpenReviewVersions, forum_id_of, review_times_of

    if args.dataset != "openreview":
        logger.error("Paper versions only exist for --dataset openreview.")
        sys.exit(1)

    versions = OpenReviewVersions(
        cache_dir=args.version_cache, text_cache=not args.no_text_cache
    )
    rows: list[dict] = []
    for i, sample in enumerate(load_dataset(args.dataset, **_wild_dataset_kwargs(args)), 1):
        if args.max_samples and i > args.max_samples:
            break
        forum_id = forum_id_of(sample)
        try:
            info = versions.resolve(
                forum_id,
                review_ids=[b.get("reviewer_id") for b in sample.get("reviews") or []],
                review_times=review_times_of(sample),
                policy=args.paper_version,
            )
            if args.prefetch:
                text, info = versions.paper_text(
                    forum_id,
                    review_ids=[b.get("reviewer_id") for b in sample.get("reviews") or []],
                    review_times=review_times_of(sample),
                    policy=args.paper_version,
                    keep_dir=args.keep_pdfs,
                )
                info.note = (info.note + " " if info.note else "") + f"{len(text)} chars"
        except Exception as exc:
            logger.warning("%s: version resolution failed (%s)", forum_id, exc)
            continue
        rows.append({"paper_id": sample["paper_id"], **info.to_dict()})

    resolved = sum(1 for r in rows if r["resolved"])
    revised = sum(1 for r in rows if r["revised_during_review"])
    path = _dump_json(
        {
            "policy": args.paper_version,
            "n_papers": len(rows),
            "n_resolved": resolved,
            "n_revised_during_review": revised,
            "revised_during_review_rate": (
                round(revised / len(rows), 4) if rows else None
            ),
            "papers": rows,
        },
        _wild_dir(args) / "paper_versions.json",
    )
    print(
        f"versions [{args.paper_version}]: {resolved}/{len(rows)} papers resolved to a "
        f"specific revision; {revised} were revised between the first and last "
        f"review (reviewers saw different versions) -> {path}"
    )


# ---------------------------------------------------------------------------
# The benchmark route (PAPER_PLAN §3-§5): four systems on the held-out test set
# ---------------------------------------------------------------------------


def _bench_dir(args: argparse.Namespace) -> Path:
    path = Path(args.output_dir) / "benchmark"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _predictions_path(args: argparse.Namespace) -> Path:
    return _bench_dir(args) / "predictions.jsonl"


def _load_split(args: argparse.Namespace, *, required: bool = True):
    from vera.benchmark.split import load_split

    split = load_split(args.output_dir)
    if split is None and required:
        logger.error(
            "No train/test split at %s — run 'split' first. Inducing a taxonomy "
            "or benchmarking without one would leak the test set.",
            Path(args.output_dir) / "benchmark" / "split.json",
        )
        sys.exit(1)
    return split


def stage_split(args: argparse.Namespace) -> None:
    """Freeze the train/test split over the mined papers."""
    from vera.benchmark.split import make_split
    from vera.wild.pipeline import read_records

    records = _dataset_records(args, conditions=["mine"])
    paper_ids = sorted({r.paper_id for r in records})
    if not paper_ids:
        logger.error("No mined papers at %s — run 'mine' first.", _errors_path(args))
        sys.exit(1)

    try:
        split = make_split(
            paper_ids, args.output_dir,
            seed=args.seed, test_ratio=args.test_ratio,
            induction_sample=args.induction_sample, force=args.reseed,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    print(
        f"split: {len(split.train)} train / {len(split.test)} test "
        f"(seed {split.seed}, test_ratio {split.test_ratio}); "
        f"{len(split.induction_sample)} train papers sampled for induction -> "
        f"{Path(args.output_dir) / 'benchmark' / 'split.json'}"
    )


def stage_benchmark(args: argparse.Namespace) -> None:
    """Run every (arm x model) over the held-out test papers."""
    from vera.benchmark.arms import build_arms, run_arms
    from vera.data.registry import load_dataset
    from vera.wild.pipeline import ledger_path_for, make_writer, read_units

    split = _load_split(args)
    test_papers = set(split.test)

    try:
        arms = build_arms(
            args.arms or ["zeroshot", "paperaudit", "spot", "induced"],
            induced_path=_wild_dir(args) / "induced_taxonomy.yaml",
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    providers = _create_providers(args)
    if not providers:
        logger.error("No providers available (see --provider).")
        sys.exit(1)

    samples = [
        s for s in load_dataset(args.dataset, **_wild_dataset_kwargs(args))
        if s["paper_id"] in test_papers
    ]
    if args.max_samples:
        samples = samples[: args.max_samples]
    if not samples:
        logger.error("None of the %d test papers were found in the dataset.", len(test_papers))
        sys.exit(1)

    predictions_path = _predictions_path(args)
    done = set()
    if args.no_resume and predictions_path.is_file():
        for path in (predictions_path, ledger_path_for(predictions_path)):
            if path.is_file():
                path.replace(path.with_suffix(path.suffix + ".bak"))
                logger.info("Existing %s moved aside", path.name)
    else:
        done = read_units(ledger_path_for(predictions_path))
        if done:
            logger.info("Resuming: %d benchmark cell(s) already done", len(done))

    records = run_arms(
        samples, arms, providers,
        done=done,
        on_unit=make_writer(predictions_path),
        concurrency=args.concurrency,
        paper_text_fn=_paper_text_fn(args),
    )
    _dump_json([a.describe() for a in arms], _bench_dir(args) / "arms.json")
    print(
        f"benchmark: {len(records)} finding(s) from {len(arms)} arm(s) x "
        f"{len(providers)} model(s) over {len(samples)} test papers -> {predictions_path}"
    )


def stage_score(args: argparse.Namespace) -> None:
    """Score the arms against the reference (or the verified gold) on the test set."""
    from vera.benchmark.score import render_markdown, score_benchmark
    from vera.wild.pipeline import read_records
    from vera.wild.reference import read_reference

    split = _load_split(args)
    test_papers = set(split.test)

    if args.restrict_papers:
        allowed = set(json.loads(Path(args.restrict_papers).read_text(encoding="utf-8")))
        missing = allowed - test_papers
        if missing:
            logger.warning("--restrict-papers lists %d paper(s) outside the test split",
                           len(missing))
        test_papers &= allowed
        logger.info("Restricted to %d exhaustively annotated paper(s)", len(test_papers))
        if not test_papers:
            logger.error("No overlap between --restrict-papers and the test split.")
            sys.exit(1)

    predictions = [
        r for r in read_records(_predictions_path(args)) if r.paper_id in test_papers
    ]

    # The taxonomy-free corpus findings ARE the zero-shot arm: same prompt, same
    # absence of a taxonomy, same schema. Reuse them rather than paying for an
    # identical call — unless the benchmark already ran a zeroshot arm, in which
    # case adding these would double-count the system.
    if not args.no_wild_zeroshot:
        from vera.paths import ZEROSHOT_ARM, load_records, zeroshot_as_arm

        if any(r.variant == ZEROSHOT_ARM for r in predictions):
            logger.info(
                "'%s' arm already present in %s — not adding the corpus "
                "zero-shot findings on top", ZEROSHOT_ARM, _predictions_path(args).name,
            )
        else:
            wild = [
                r for r in load_records(args.data_dir, conditions=["wild"])
                if r.paper_id in test_papers
            ]
            reused = zeroshot_as_arm(wild)
            if reused:
                logger.info(
                    "Scoring %d taxonomy-free finding(s) from %s as the '%s' arm "
                    "(%d test papers)",
                    len(reused), _records_path(args, "wild").name, ZEROSHOT_ARM,
                    len({r.paper_id for r in reused}),
                )
                predictions.extend(reused)

    if not predictions:
        logger.error(
            "No predictions to score. Run 'benchmark', or produce the "
            "taxonomy-free findings with: python run.py verify --condition wild"
        )
        sys.exit(1)

    targets_by_paper: dict = {}
    if args.mode == "gold":
        gold_path = Path(args.gold) if args.gold else _bench_dir(args) / "gold.jsonl"
        gold = [r for r in read_records(gold_path) if r.paper_id in test_papers]
        if not gold:
            logger.error(
                "No verified gold at %s. Produce it by adjudicating the test "
                "papers (see 'precision-sample'), or use --mode reference.",
                gold_path,
            )
            sys.exit(1)
        for record in gold:
            targets_by_paper.setdefault(record.paper_id, []).append(record)
    else:
        ref_path = _reference_path(args)
        if not ref_path.is_file():
            logger.error("No reference at %s — run 'reference' first.", ref_path)
            sys.exit(1)
        by_id = {r.error_id: r for r in _dataset_records(args, conditions=["mine"])}
        n_missing = 0
        for entry in read_reference(ref_path):
            if entry.paper_id not in test_papers or not entry.is_error:
                continue
            record = by_id.get(entry.representative_id)
            if record is None:
                n_missing += 1
                continue
            targets_by_paper.setdefault(entry.paper_id, []).append(record)
        if n_missing:
            logger.warning("%d reference entries had no representative record", n_missing)

    # Papers with predictions but no targets still count: a paper where
    # reviewers reported nothing is a paper where every finding is novel.
    for record in predictions:
        targets_by_paper.setdefault(record.paper_id, [])

    report = score_benchmark(
        predictions,
        targets_by_paper,
        _matcher_for(args),
        mode=args.mode,
        include_related=args.include_related,
        bootstrap=args.bootstrap,
        alpha=args.alpha,
        seed=args.seed,
        proposed=args.proposed_arm,
        per_model=not args.no_per_model,
    )
    if "error" in report:
        logger.error("%s", report["error"])
        sys.exit(1)

    arms_meta = []
    arms_path = _bench_dir(args) / "arms.json"
    if arms_path.is_file():
        arms_meta = json.loads(arms_path.read_text(encoding="utf-8"))

    # Written twice: a canonical name the paper's number script reads, and a
    # per-matcher archive so an `llm` run does not overwrite the `embedding`
    # one — comparing the two matchers is the point of having both.
    markdown = render_markdown(report, arms_meta)
    path = _dump_json(report, _bench_dir(args) / f"scores_{args.mode}.json")
    md_path = _bench_dir(args) / f"scores_{args.mode}.md"
    md_path.write_text(markdown, encoding="utf-8")

    suffix = f"{args.mode}_{args.matcher}"
    if args.matcher == "embedding":
        suffix += f"_t{args.match_threshold:g}"
    if args.include_related:
        suffix += "_related"
    _dump_json(report, _bench_dir(args) / f"scores_{suffix}.json")
    (_bench_dir(args) / f"scores_{suffix}.md").write_text(markdown, encoding="utf-8")

    headline = report["metrics"][0]
    ranking = sorted(
        report["per_arm"].items(), key=lambda kv: -(kv[1].get(headline) or 0)
    )
    summary = ", ".join(
        f"{arm} {s.get(headline):.3f}" if isinstance(s.get(headline), float) else f"{arm} n/a"
        for arm, s in ranking
    )
    print(f"score ({args.mode}, {headline}): {summary} -> {path} and {md_path}")


def _candidates_path(args: argparse.Namespace) -> Path:
    return _wild_dir(args) / "candidates.jsonl"


def stage_candidates(args: argparse.Namespace) -> None:
    """Build the H u L candidate universe with per-channel votes."""
    from vera.estimate.candidates import build_candidates, pattern_table
    from vera.wild.reference import read_reference

    ref_path = _reference_path(args)
    if not ref_path.is_file():
        logger.error("No reference at %s — run 'reference' first.", ref_path)
        sys.exit(1)

    records = _dataset_records(args)
    by_id = {r.error_id: r for r in records}
    llm = [r for r in records if r.condition == "wild"]
    if not llm:
        logger.error(
            "No blind-LLM findings — run: python run.py verify --condition wild"
        )
        sys.exit(1)

    papers = None
    if args.split_role and args.split_role != "all":
        split = _load_split(args)
        papers = split.papers(args.split_role)
        logger.info("Restricted to %d %s paper(s)", len(papers), args.split_role)

    candidates = build_candidates(
        read_reference(ref_path), llm, by_id, _matcher_for(args),
        papers=papers, include_related=args.include_related,
    )
    path = _candidates_path(args)
    with open(path, "w", encoding="utf-8") as fh:
        for candidate in candidates:
            fh.write(json.dumps(candidate.to_dict(), ensure_ascii=False) + "\n")

    patterns = pattern_table(candidates)
    _dump_json(
        {"n_candidates": len(candidates),
         "n_papers": len({c.paper_id for c in candidates}),
         "patterns": patterns,
         "channels": {
             ch: sum(1 for c in candidates if c.channel == ch)
             for ch in ("human_only", "llm_only", "both")}},
        _wild_dir(args) / "candidates_summary.json",
    )
    both = sum(1 for c in candidates if c.channel == "both")
    print(f"candidates: {len(candidates)} over "
          f"{len({c.paper_id for c in candidates})} papers "
          f"({both} found by both channels) -> {path}")


def stage_estimate(args: argparse.Namespace) -> None:
    """Capture-recapture and Bayesian latent-class estimates."""
    from vera.estimate.candidates import Candidate, pattern_table
    from vera.estimate.estimators import LCAPrior, capture_recapture, dependence_bracket
    from vera.estimate.report import render_markdown

    path = _candidates_path(args)
    if not path.is_file():
        logger.error("No candidate universe at %s — run 'candidates' first.", path)
        sys.exit(1)
    candidates = []
    with open(path, encoding="utf-8", newline="") as fh:
        for line in fh:
            if line.strip():
                candidates.append(Candidate.from_dict(json.loads(line)))
    if not candidates:
        logger.error("The candidate universe is empty.")
        sys.exit(1)

    report = {
        "n_candidates": len(candidates),
        "n_papers": len({c.paper_id for c in candidates}),
        "matcher": args.matcher,
        "match_threshold": args.match_threshold if args.matcher == "embedding" else None,
        "patterns": pattern_table(candidates),
        "capture_recapture": capture_recapture(candidates),
    }
    if not args.no_lca:
        logger.info("Fitting the latent-class model (%d draws x 3 variants)", args.lca_draws)
        report["latent_class"] = dependence_bracket(
            candidates, draws=args.lca_draws, burn_in=args.lca_burn_in,
            seed=args.seed, prior=LCAPrior(),
        )

    out = _dump_json(report, _wild_dir(args) / "estimates.json")
    md = _wild_dir(args) / "estimates.md"
    md.write_text(render_markdown(report), encoding="utf-8")

    cr = report["capture_recapture"]
    print(f"estimate: capture-recapture N_hat={cr.get('N_hat_chapman')} "
          f"(overlap {cr.get('n_overlap')}/{cr.get('n_observed_union')}, "
          f"dependence ratio "
          f"{cr.get('dependence_diagnostic', {}).get('ratio_observed_to_expected')})")
    if "latent_class" in report:
        bracket = report["latent_class"]["assumption_bracket"]["team_recall_human"]
        print(f"          LCA team human recall in "
              f"[{bracket['low']:.3f}, {bracket['high']:.3f}] across the "
              f"dependence bracket -> {out} and {md}")


def stage_coverage(args: argparse.Namespace) -> None:
    from vera.wild.matching import align_corpus, coverage_report

    if args.unit == "distinct":
        # Distinct errors are the *output* of this stage; aligning them would
        # be circular.
        logger.warning("coverage always aligns individual reports; ignoring --unit distinct")
        args.unit = "mention"
    records = _load_pool(args)
    matcher = _matcher_for(args)

    components, pairs = align_corpus(
        records, matcher, include_related=args.include_related
    )
    # The report also counts the non-error objections, which are excluded from
    # alignment but are part of the E1 error/non-error measurement.
    report = coverage_report(
        components, _load_pool(args, errors_only=False), matcher_name=matcher.name
    )

    out = _wild_dir(args)
    with open(out / "components.jsonl", "w", encoding="utf-8") as fh:
        for c in components:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    with open(out / "matches.jsonl", "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(vars(p), ensure_ascii=False) + "\n")
    path = _dump_json(report, out / f"coverage_{matcher.name}.json")

    reviewer = report["reviewer_coverage"]
    print(
        f"coverage ({matcher.name}): {len(records)} mentions -> {len(components)} "
        f"distinct errors; reviewer singleton rate {reviewer['singleton_rate']}, "
        f"mean pairwise coverage "
        f"{(list(reviewer['per_extractor'].values()) or [{}])[0].get('mean_coverage')}; "
        f"written to {path}"
    )


def stage_cluster(args: argparse.Namespace) -> None:
    from vera.cluster.route import embedding_route

    records = _load_pool(args)
    label_provider = None if args.no_cluster_labels else _judge_provider(args)

    result = embedding_route(
        records,
        embedder_name=args.embedder,
        embedder_model=args.embedder_model,
        algorithm=args.algorithm,
        k=args.k,
        k_range=_k_range(args.k_range),
        criterion=args.selection_criterion,
        with_stability=not args.no_stability,
        cache_dir=str(_wild_dir(args) / "cache"),
        label_provider=label_provider,
        random_state=args.seed,
    )
    result["n_errors"] = len(records)
    path = _dump_json(result, _wild_dir(args) / "clusters_embedding.json")
    print(f"cluster: {args.algorithm} on {len(records)} errors -> "
          f"k={result['k']}, silhouette={result['scores'].get('silhouette')}; "
          f"written to {path}")


def stage_induce(args: argparse.Namespace) -> None:
    from vera.cluster.llm_cluster import taxonomy_to_yaml_dict
    from vera.cluster.route import llm_route

    import yaml

    records = _load_pool(args)
    result = llm_route(
        records,
        _judge_provider(args),
        batch_size=args.induce_batch_size,
        random_state=args.seed,
    )
    result["n_errors"] = len(records)
    out = _wild_dir(args)
    path = _dump_json(result, out / "clusters_llm.json")

    taxonomy_path = out / "induced_taxonomy.yaml"
    with open(taxonomy_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(
            taxonomy_to_yaml_dict(result["taxonomy"], sizes=result.get("sizes")),
            fh, sort_keys=False, allow_unicode=True,
        )
    print(f"induce: {len(result['taxonomy'])} categories over {len(records)} errors; "
          f"{path} and {taxonomy_path}")


def stage_compare_clusters(args: argparse.Namespace) -> None:
    from vera.cluster.compare import assignments_to_map, cross_route_summary

    out = _wild_dir(args)
    embedding_path, llm_path = out / "clusters_embedding.json", out / "clusters_llm.json"
    if not embedding_path.is_file() or not llm_path.is_file():
        logger.error("Need both %s and %s — run 'cluster' and 'induce' first.",
                     embedding_path, llm_path)
        sys.exit(1)

    with open(embedding_path, encoding="utf-8") as fh:
        embedding = json.load(fh)
    with open(llm_path, encoding="utf-8") as fh:
        llm = json.load(fh)

    baseline_map = None
    mapping_path = out / "baseline_mappings.json"
    if mapping_path.is_file():
        with open(mapping_path, encoding="utf-8") as fh:
            mappings = json.load(fh)
        first = next(iter(mappings.values()), {})
        baseline_map = {eid: m["module_id"] for eid, m in first.items()} if first else None

    summary = cross_route_summary(
        assignments_to_map(embedding["assignments"]),
        assignments_to_map(llm["assignments"]),
        baseline_map=baseline_map,
    )
    path = _dump_json(summary, out / "cluster_comparison.json")
    ari = summary["embedding_vs_llm"].get("adjusted_rand")
    print(f"compare-clusters: embedding vs LLM adjusted Rand = {ari}; written to {path}")


def stage_map_baseline(args: argparse.Namespace) -> None:
    from vera.pipeline.extractor import load_taxonomy
    from vera.wild.baseline import baseline_coverage, map_to_baseline

    records = _load_pool(args)
    provider = _judge_provider(args)
    out = _wild_dir(args)

    cluster_map = None
    llm_path = out / "clusters_llm.json"
    if llm_path.is_file():
        with open(llm_path, encoding="utf-8") as fh:
            cluster_map = {
                eid: a["category_id"] for eid, a in json.load(fh)["assignments"].items()
            }

    taxonomy_paths = args.baseline_taxonomies or [args.taxonomy]
    all_mappings: dict = {}
    reports: dict = {}
    for taxonomy_path in taxonomy_paths:
        name = Path(taxonomy_path).stem
        taxonomy = load_taxonomy(taxonomy_path)
        mappings = map_to_baseline(records, taxonomy, provider, taxonomy_name=name)
        all_mappings[name] = mappings
        reports[name] = baseline_coverage(
            records, mappings, taxonomy, cluster_map=cluster_map, taxonomy_name=name
        )
        print(f"map-baseline [{name}]: outside rate "
              f"{reports[name]['outside_rate']}, "
              f"{len(reports[name]['dead_modules'])}/{reports[name]['n_modules']} "
              f"dead module(s)")

    _dump_json(all_mappings, out / "baseline_mappings.json")
    path = _dump_json(reports, out / "baseline_coverage.json")
    print(f"map-baseline: written to {path}")


def stage_precision_sample(args: argparse.Namespace) -> None:
    from vera.wild.matching import Component
    from vera.wild.pipeline import read_records
    from vera.wild.precision import sample_for_annotation, write_sample

    out = _wild_dir(args)
    records = _dataset_records(args)
    if not records:
        logger.error("No errors found at %s — run 'mine' first.", _errors_path(args))
        sys.exit(1)

    components: list = []
    components_path = out / "components.jsonl"
    if components_path.is_file():
        with open(components_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    components.append(Component(
                        paper_id=row["paper_id"],
                        error_ids=row["error_ids"],
                        streams=set(row["streams"]),
                        conditions=set(row["conditions"]),
                        extractors=set(row["extractors"]),
                        reviewers=set(row["reviewers"]),
                        representative=row.get("representative", ""),
                    ))
    else:
        logger.warning(
            "No components.jsonl — sampling without corroboration strata. "
            "Run 'coverage' first for the intended stratification."
        )

    sample = sample_for_annotation(
        records, components, n=args.precision_n, random_state=args.seed
    )
    path = write_sample(sample, out / "precision_sample.csv")
    _dump_json(
        {"weights": sample["weights"], "strata_sizes": sample["strata_sizes"],
         "verdicts": sample["verdicts"]},
        out / "precision_sample.meta.json",
    )
    print(f"precision-sample: {sample['n_sampled']} rows across "
          f"{len(sample['strata_sizes'])} strata -> {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _resolve_taxonomy_args(args: argparse.Namespace) -> None:
    """Turn every taxonomy spec on the command line into a path, in place.

    An unresolvable spec is left untouched so the stage that needs it still
    reports the user's own string in its error.
    """
    from vera.taxonomy import resolve_taxonomy_path

    def resolve(spec: str) -> str:
        try:
            return str(resolve_taxonomy_path(spec))
        except FileNotFoundError:
            return spec

    args.taxonomy = resolve(args.taxonomy)
    if args.baseline_taxonomies:
        args.baseline_taxonomies = [resolve(t) for t in args.baseline_taxonomies]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --taxonomy accepts short names (paperaudit, spot, ...); resolve them to
    # paths once, here, so every stage downstream still sees a plain path.
    _resolve_taxonomy_args(args)

    # Only the stages that actually consult a baseline taxonomy require one;
    # the taxonomy-free stages must run without it.  ``audit`` resolves and
    # reports its own.
    needs_taxonomy = {"annotate", "aggregate", "analyze", "all", "extract",
                      "map-baseline", "wild"}
    if args.command in needs_taxonomy and not Path(args.taxonomy).is_file():
        logger.error("Taxonomy file not found: %s", args.taxonomy)
        sys.exit(1)

    stages = {
        "audit": stage_audit,
        "split": stage_split,
        "benchmark": stage_benchmark,
        "score": stage_score,
        "mine": stage_mine,
        "verify": stage_verify,
        "reference": stage_reference,
        "evaluate": stage_evaluate,
        "candidates": stage_candidates,
        "estimate": stage_estimate,
        "versions": stage_versions,
        "coverage": stage_coverage,
        "cluster": stage_cluster,
        "induce": stage_induce,
        "compare-clusters": stage_compare_clusters,
        "map-baseline": stage_map_baseline,
        "precision-sample": stage_precision_sample,
        "annotate": stage_annotate,
        "aggregate": stage_aggregate,
        "analyze": stage_analyze,
        "extract": stage_extract,
    }

    if args.command in stages:
        stages[args.command](args)
    elif args.command == "all":
        stage_annotate(args)
        stage_aggregate(args)
        stage_analyze(args)
    elif args.command == "wild":
        stage_mine(args)
        for condition in ("wild", "guided"):
            args.condition = condition
            stage_verify(args)
        # The reference (aggregated 'mine') is what the verifiers are scored
        # against, so it has to exist before the evaluation.
        stage_reference(args)
        stage_evaluate(args)
        stage_coverage(args)
        stage_cluster(args)
        stage_induce(args)
        stage_map_baseline(args)
        stage_compare_clusters(args)
        stage_precision_sample(args)


if __name__ == "__main__":
    main()
