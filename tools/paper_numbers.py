#!/usr/bin/env python3
"""
Regenerate the paper's numbers from the pipeline outputs.

Writes a LaTeX macro file (``numbers.tex``) that ``main.tex`` inputs, so no
number is ever typed into the manuscript by hand.  Re-run it after any stage
finishes and the paper updates:

    python tools/paper_numbers.py --output-dir output \
        --out NeurIPS_Paper_Source/numbers.tex

Every macro that cannot be computed yet is emitted as ``\\VeraTBD``, which
renders as a visible red TBD — an unfinished experiment shows up in the draft
instead of silently reading as a real result.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

# Macro name -> value; None becomes \VeraTBD.
Macros = Dict[str, Optional[str]]


def _read_jsonl(path: Path):
    if not path.is_file():
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _pct(num: float, den: float, digits: int = 1) -> Optional[str]:
    return f"{100 * num / den:.{digits}f}" if den else None


def _num(value: Any, digits: int = 3) -> Optional[str]:
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}" if isinstance(value, float) else f"{value:,}"
    return None


def _int(value: Any) -> Optional[str]:
    return f"{value:,}" if isinstance(value, int) else None


# ---------------------------------------------------------------------------
# The corpus itself
# ---------------------------------------------------------------------------


def corpus_macros(wild_dir: Path) -> Macros:
    m: Macros = {}
    records = list(_read_jsonl(wild_dir / "errors.jsonl"))
    if not records:
        return m

    by_condition = Counter(r.get("condition") for r in records)
    papers = defaultdict(set)
    reviewers = defaultdict(set)
    extractors = defaultdict(set)
    errors = Counter()
    objections = Counter()
    severity = Counter()
    verifiability = Counter()
    objection_kinds = Counter()
    versions = Counter()

    for r in records:
        condition = r.get("condition")
        papers[condition].add(r.get("paper_id"))
        extractors[condition].add(r.get("extractor"))
        if condition == "mine":
            reviewers[r.get("paper_id")].add(r.get("source_id"))
        if r.get("is_error"):
            errors[condition] += 1
            severity[r.get("severity") or "unstated"] += 1
            verifiability[r.get("verifiability") or "unstated"] += 1
        else:
            objections[condition] += 1
            objection_kinds[r.get("objection_kind") or "other"] += 1
        versions[(r.get("metadata") or {}).get("paper_version", "unversioned")] += 1

    n_mine = by_condition.get("mine", 0)
    m["VeraNPapers"] = _int(len(papers.get("mine", ())))
    m["VeraNReviews"] = _int(sum(len(v) for v in reviewers.values()))
    m["VeraReviewersPerPaper"] = (
        f"{sum(len(v) for v in reviewers.values()) / len(reviewers):.2f}" if reviewers else None
    )
    m["VeraNMiningModels"] = _int(len(extractors.get("mine", ())))
    m["VeraMiningModels"] = ", ".join(
        f"\\texttt{{{e.replace('_', '-')}}}" for e in sorted(extractors.get("mine", ()))
    ) or None

    m["VeraNMineRecords"] = _int(n_mine)
    m["VeraNMineErrors"] = _int(errors.get("mine", 0))
    m["VeraNMineObjections"] = _int(objections.get("mine", 0))
    m["VeraErrorShare"] = _pct(errors.get("mine", 0), n_mine)
    m["VeraObjectionShare"] = _pct(objections.get("mine", 0), n_mine)

    for condition in ("wild", "guided"):
        suffix = condition.capitalize()
        m[f"VeraN{suffix}Findings"] = _int(errors.get(condition, 0)) if errors.get(condition) else None
        m[f"VeraN{suffix}Papers"] = _int(len(papers.get(condition, ()))) or None
        m[f"VeraN{suffix}Models"] = _int(len(extractors.get(condition, ()))) or None

    # Severity / verifiability of mined errors (shares of reported errors).
    total_err = sum(severity.values())
    for key in ("fatal", "major", "minor", "cosmetic"):
        m[f"VeraSev{key.capitalize()}"] = _pct(severity.get(key, 0), total_err)
    for key in ("internal", "external", "computational"):
        m[f"VeraVerif{key.capitalize()}"] = _pct(verifiability.get(key, 0), total_err)

    # The three commonest non-error objection kinds, for the intro's claim that
    # most of peer review is not about correctness.
    total_obj = sum(objection_kinds.values())
    for i, (kind, count) in enumerate(objection_kinds.most_common(3), start=1):
        m[f"VeraObjKind{_word(i)}"] = kind.replace("_", " ")
        m[f"VeraObjKind{_word(i)}Pct"] = _pct(count, total_obj)

    unversioned = versions.get("unversioned", 0)
    m["VeraUnversionedShare"] = _pct(unversioned, sum(versions.values()))
    return m


def _word(i: int) -> str:
    return {1: "One", 2: "Two", 3: "Three"}[i]


# ---------------------------------------------------------------------------
# Derived artefacts
# ---------------------------------------------------------------------------


def reference_macros(wild_dir: Path) -> Macros:
    report = _read_json(wild_dir / "reference_report.json")
    extraction = report.get("extraction", {})
    reference = report.get("reference", {})
    kept = extraction.get("n_kept_by_policy", {})
    return {
        "VeraRefPolicy": report.get("agreement_policy"),
        "VeraRefNErrors": _int(reference.get("n_reference_errors")),
        "VeraRefNPapers": _int(reference.get("n_papers")),
        "VeraRefPerPaper": _num(reference.get("mean_errors_per_paper"), 2),
        "VeraRefCorroborated": _num(reference.get("corroborated_rate")),
        "VeraRefSingleton": _num(reference.get("singleton_rate")),
        "VeraExtractorSupport": _num(extraction.get("mean_extractor_support_rate")),
        "VeraSingleExtractorRate": _num(extraction.get("single_extractor_rate")),
        "VeraSplitVoteRate": _num(extraction.get("is_error_split_vote_rate")),
        "VeraKeptUnion": _int(kept.get("union")),
        "VeraKeptMajority": _int(kept.get("majority")),
        "VeraKeptAll": _int(kept.get("all")),
    }


def evaluation_macros(wild_dir: Path) -> Macros:
    report = _read_json(wild_dir / "evaluation.json")
    m: Macros = {}
    per_stream = report.get("per_stream", {})
    loo = report.get("leave_one_out", {})

    m["VeraEvalNReference"] = _int(report.get("n_reference_errors"))
    m["VeraEvalNPapers"] = _int(report.get("n_papers"))
    m["VeraHumanLOO"] = _num(loo.get("human_reviewer_recall"))
    m["VeraLOOFolds"] = _int(loo.get("n_folds"))

    # Every key is always emitted, filled or \VeraTBD: a macro this file omits
    # is an undefined control sequence in the manuscript, i.e. a build failure
    # rather than a visible gap.
    best = max(per_stream.items(), key=lambda kv: kv[1].get("recall") or 0, default=None)
    m["VeraBestStream"] = f"\\texttt{{{best[0].replace('_', '-')}}}" if best else None
    m["VeraBestRecall"] = _num(best[1].get("recall")) if best else None
    m["VeraBestNovelRate"] = _num(best[1].get("novel_rate")) if best else None

    for condition in ("wild", "guided"):
        pooled = (report.get("pooled") or {}).get(condition, {})
        m[f"VeraPooled{condition.capitalize()}Recall"] = _num(pooled.get("pooled_recall"))

    top = max((loo.get("model_recall") or {}).items(), key=lambda kv: kv[1] or 0, default=None)
    m["VeraBestModelLOO"] = _num(top[1]) if top else None
    return m


def taxonomy_macros(wild_dir: Path) -> Macros:
    embedding = _read_json(wild_dir / "clusters_embedding.json")
    llm = _read_json(wild_dir / "clusters_llm.json")
    comparison = _read_json(wild_dir / "cluster_comparison.json")
    baseline = _read_json(wild_dir / "baseline_coverage.json")

    m: Macros = {
        "VeraEmbeddingK": _int(embedding.get("k")),
        "VeraEmbeddingSilhouette": _num((embedding.get("scores") or {}).get("silhouette")),
        "VeraInducedK": _int(len(llm.get("taxonomy", [])) or None),
        "VeraRouteARI": _num((comparison.get("embedding_vs_llm") or {}).get("adjusted_rand")),
    }
    for name, key in (("task_based", "TaskBased"), ("paperaudit", "PaperAudit"), ("spot", "Spot")):
        entry = baseline.get(name) or baseline.get(f"taxonomy_{name}") or {}
        m[f"VeraOutside{key}"] = _num(entry.get("outside_rate"))
        m[f"VeraDead{key}"] = _int(len(entry.get("dead_modules", [])) or None)
        m[f"VeraNModules{key}"] = _int(entry.get("n_modules"))
    return m


ARMS = ("zeroshot", "paperaudit", "spot", "induced")
METRIC_MACRO = {
    "precision": "Precision", "recall": "Recall", "f1": "Fone",
    "novel_rate": "Novel",
}


def _arm_macro(arm: str) -> str:
    """A TeX-safe CamelCase fragment for an arm id (no digits or underscores)."""
    return "".join(part.capitalize() for part in arm.replace("-", "_").split("_"))


def benchmark_macros(bench_dir: Path) -> Macros:
    """The core comparison: four systems on the held-out test set.

    Gold-mode scores are preferred when the manual verification exists, since
    those are the P/R/F1 the plan asks for; otherwise the reference-mode scores
    stand in and ``\\VeraScoreMode`` says which the table is showing.
    """
    m: Macros = {}
    split = _read_json(bench_dir / "split.json")
    m["VeraNTrain"] = _int(split.get("n_train"))
    m["VeraNTest"] = _int(split.get("n_test"))
    m["VeraNInductionSample"] = _int(split.get("n_induction_sample"))
    m["VeraTestRatio"] = _num(split.get("test_ratio"), 2)

    gold = _read_json(bench_dir / "scores_gold.json")
    reference = _read_json(bench_dir / "scores_reference.json")
    report = gold or reference
    m["VeraScoreMode"] = (
        "manually verified gold" if gold else ("mined reviewer reference" if reference else None)
    )
    m["VeraNTestTargets"] = _int(report.get("n_targets"))
    m["VeraBootstrapDraws"] = _int(report.get("bootstrap_draws"))
    m["VeraProposedArm"] = report.get("proposed_arm")

    per_arm = report.get("per_arm", {})
    for arm in ARMS:
        entry = per_arm.get(arm, {})
        tag = _arm_macro(arm)
        m[f"VeraArm{tag}Findings"] = _int(entry.get("n_findings"))
        for metric, metric_tag in METRIC_MACRO.items():
            value = entry.get(metric)
            m[f"VeraArm{tag}{metric_tag}"] = _num(value)
            ci = (entry.get("ci") or {}).get(metric)
            m[f"VeraArm{tag}{metric_tag}CI"] = (
                f"[{ci['lo']:.3f}, {ci['hi']:.3f}]" if ci else None
            )

    # Paired differences against the proposed arm, on the headline metric.
    headline = "f1" if gold else "recall"
    m["VeraHeadlineMetric"] = {"f1": "F1", "recall": "recall"}[headline]
    proposed = report.get("proposed_arm", "induced")
    for arm in ARMS:
        if arm == proposed:
            continue
        tag = _arm_macro(arm)
        diff = ((report.get("comparisons") or {}).get(f"{proposed}_vs_{arm}") or {}).get(headline)
        m[f"VeraDiff{tag}"] = (
            f"{diff['difference']:+.3f}" if diff and diff.get("difference") is not None else None
        )
        m[f"VeraDiff{tag}CI"] = (
            f"[{diff['lo']:+.3f}, {diff['hi']:+.3f}]" if diff and "lo" in diff else None
        )
        m[f"VeraDiff{tag}P"] = _num(diff.get("p_value")) if diff else None
    return m


def coverage_macros(wild_dir: Path) -> Macros:
    report = {}
    for candidate in sorted(wild_dir.glob("coverage_*.json")):
        report = _read_json(candidate)
        break
    reviewer = report.get("reviewer_coverage", {})
    return {
        "VeraReviewerSingleton": _num(reviewer.get("singleton_rate")),
        "VeraReviewerCorroborated": _num(reviewer.get("corroborated_rate")),
        "VeraDistinctErrors": _int(reviewer.get("n_distinct_errors")),
        "VeraTransitiveMerge": _num(report.get("transitive_merge_rate")),
    }


def version_macros(wild_dir: Path) -> Macros:
    report = _read_json(wild_dir / "paper_versions.json")
    return {
        "VeraVersionPolicy": report.get("policy"),
        "VeraNVersioned": _int(report.get("n_papers")),
        "VeraVersionResolved": _int(report.get("n_resolved")),
        "VeraRevisedDuringReview": _int(report.get("n_revised_during_review")),
        "VeraRevisedDuringReviewRate": _num(report.get("revised_during_review_rate")),
    }


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------


HEADER = r"""% Generated by tools/paper_numbers.py -- DO NOT EDIT BY HAND.
% Re-run:  python tools/paper_numbers.py --output-dir output --out NeurIPS_Paper_Source/numbers.tex
%
% \VeraTBD marks a quantity the pipeline has not produced yet; it renders in
% red so an unfinished experiment cannot be mistaken for a result.
\providecommand{\VeraTBD}{\textcolor{red}{\textbf{[TBD]}}}
"""


def emit(macros: Macros, path: Path, *, source: str) -> int:
    lines = [HEADER, f"% Source: {source}", ""]
    missing = 0
    for name in sorted(macros):
        value = macros[name]
        if value is None or value == "":
            missing += 1
            lines.append(f"\\providecommand{{\\{name}}}{{\\VeraTBD}}")
        else:
            lines.append(f"\\providecommand{{\\{name}}}{{{value}}}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="output")
    parser.add_argument("--out", default="NeurIPS_Paper_Source/numbers.tex")
    args = parser.parse_args()

    wild_dir = Path(args.output_dir) / "wild"
    macros: Macros = {}
    for fn in (corpus_macros, reference_macros, evaluation_macros,
               taxonomy_macros, coverage_macros, version_macros):
        macros.update(fn(wild_dir))
    macros.update(benchmark_macros(Path(args.output_dir) / "benchmark"))

    out = Path(args.out)
    missing = emit(macros, out, source=str(wild_dir))
    filled = len(macros) - missing
    print(f"paper_numbers: {filled}/{len(macros)} macros filled from {wild_dir} -> {out}")
    if missing:
        print(f"  {missing} still \\VeraTBD (stage not run yet):")
        for name in sorted(n for n, v in macros.items() if not v):
            print(f"    \\{name}")


if __name__ == "__main__":
    main()
