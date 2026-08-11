"""
Initial analysis of the VERA weak-label benchmark.

Consumes:
- annotations.jsonl  (paper × module × provider rows)
- weak_labels.jsonl  (paper × module aggregated rows)
- agreement.json     (inter-annotator agreement statistics)

Produces:
- report.md          (human-readable summary)
- tables/*.csv       (the underlying tables)

Analyses:
1. Dataset / label overview
2. Weak-label distribution per module
3. Reviewer signal vs. paper grounding (review_flags × weak_label)
4. Severity distribution among present errors
5. Per-conference error profile
6. Per-provider "present" rates (annotator bias)
7. Module co-occurrence at the paper level
8. Inter-annotator agreement
9. Example high-confidence evidence per module
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)


def run_analysis(
    *,
    annotations: List[Dict[str, Any]],
    weak_labels: List[Dict[str, Any]],
    agreement: Dict[str, Any],
    output_dir: str | Path,
) -> Path:
    """Run all analyses and write report.md + tables. Returns report path."""
    output_dir = Path(output_dir)
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    ann = pd.DataFrame(annotations)
    wl = pd.DataFrame(weak_labels)

    sections: List[str] = ["# VERA benchmark — initial analysis\n"]

    # ------------------------------------------------------------------
    # 1. Overview
    # ------------------------------------------------------------------
    n_papers = wl["paper_id"].nunique() if not wl.empty else 0
    n_modules = wl["module_id"].nunique() if not wl.empty else 0
    providers = sorted(ann["provider"].unique()) if not ann.empty else []
    sections.append(
        "## 1. Overview\n\n"
        f"- Papers: **{n_papers}**\n"
        f"- Taxonomy modules: **{n_modules}**\n"
        f"- Annotators (LLM providers): **{len(providers)}** ({', '.join(providers)})\n"
        f"- Annotation rows: **{len(ann)}**\n"
        f"- Weak-label rows (paper × module): **{len(wl)}**\n"
    )

    if wl.empty:
        report_path = output_dir / "report.md"
        report_path.write_text("\n".join(sections), encoding="utf-8")
        logger.warning("No weak labels — wrote overview-only report.")
        return report_path

    # ------------------------------------------------------------------
    # 2. Weak-label distribution per module
    # ------------------------------------------------------------------
    dist = (
        wl.pivot_table(index=["module_id", "module_name"], columns="weak_label",
                       values="paper_id", aggfunc="count", fill_value=0)
        .reset_index()
    )
    for col in ("present", "absent", "unverifiable", "uncertain"):
        if col not in dist.columns:
            dist[col] = 0
    dist["present_rate"] = (dist["present"] / n_papers).round(3)
    dist = dist.sort_values("present_rate", ascending=False)
    dist.to_csv(tables_dir / "label_distribution.csv", index=False)
    sections.append(
        "## 2. Weak-label distribution per module\n\n"
        + _md_table(dist[["module_id", "present", "absent", "unverifiable", "uncertain", "present_rate"]])
    )

    # ------------------------------------------------------------------
    # 3. Reviewer signal vs. paper grounding
    # ------------------------------------------------------------------
    cross = (
        wl.groupby("module_id")
        .apply(_review_vs_grounding, include_groups=False)
        .reset_index()
    )
    cross.to_csv(tables_dir / "review_vs_grounding.csv", index=False)
    sections.append(
        "## 3. Reviewer signal vs. paper grounding\n\n"
        "How often reviews flag an error type vs. how often annotators could "
        "ground it in the paper. `flagged_and_present` = confirmed reviewer "
        "complaints; `flagged_not_grounded` = reviewer complaints that could not "
        "be verified from the paper text; `present_unflagged` = errors the "
        "annotators found that no reviewer mentioned.\n\n"
        + _md_table(cross)
    )

    # ------------------------------------------------------------------
    # 4. Severity among present errors
    # ------------------------------------------------------------------
    present = wl[wl["weak_label"] == "present"]
    if not present.empty:
        sev = (
            present.pivot_table(index="module_id", columns="severity",
                                values="paper_id", aggfunc="count", fill_value=0)
            .reset_index()
        )
        sev.to_csv(tables_dir / "severity_distribution.csv", index=False)
        sections.append("## 4. Severity distribution (present errors)\n\n" + _md_table(sev))
    else:
        sections.append("## 4. Severity distribution (present errors)\n\nNo present errors.\n")

    # ------------------------------------------------------------------
    # 5. Per-conference error profile
    # ------------------------------------------------------------------
    if "paper_conference" in ann.columns:
        conf_map = ann.drop_duplicates("paper_id").set_index("paper_id")["paper_conference"]
        wl2 = wl.assign(conference=wl["paper_id"].map(conf_map))
        conf = (
            wl2[wl2["weak_label"] == "present"]
            .pivot_table(index="conference", columns="module_id",
                         values="paper_id", aggfunc="count", fill_value=0)
            .reset_index()
        )
        papers_per_conf = wl2.groupby("conference")["paper_id"].nunique().rename("n_papers")
        conf = conf.merge(papers_per_conf, on="conference")
        conf.to_csv(tables_dir / "per_conference.csv", index=False)
        sections.append(
            "## 5. Present-error counts per conference\n\n" + _md_table(conf)
        )

    # ------------------------------------------------------------------
    # 6. Per-provider present rates (annotator bias)
    # ------------------------------------------------------------------
    prov = (
        ann.assign(is_present=(ann["label"] == "present").astype(int))
        .pivot_table(index="module_id", columns="provider",
                     values="is_present", aggfunc="mean")
        .round(3)
        .reset_index()
    )
    prov.to_csv(tables_dir / "provider_present_rates.csv", index=False)
    sections.append(
        "## 6. Per-provider 'present' rate per module\n\n"
        "Systematic differences between columns indicate annotator bias "
        "(one model flags an error type far more often than the others).\n\n"
        + _md_table(prov)
    )

    # ------------------------------------------------------------------
    # 7. Module co-occurrence
    # ------------------------------------------------------------------
    if not present.empty:
        pm = present.assign(v=1).pivot_table(
            index="paper_id", columns="module_id", values="v", fill_value=0
        )
        cooc = pm.T.dot(pm)
        cooc.to_csv(tables_dir / "module_cooccurrence.csv")
        sections.append(
            "## 7. Module co-occurrence (papers where both errors are present)\n\n"
            + _md_table(cooc.reset_index())
        )

    # ------------------------------------------------------------------
    # 8. Agreement
    # ------------------------------------------------------------------
    kappa = agreement.get("overall_fleiss_kappa")
    per_mod = agreement.get("per_module_fleiss_kappa", {})
    pair = agreement.get("pairwise_agreement", {})
    lines = [
        "## 8. Inter-annotator agreement\n",
        f"- Items (paper × module): {agreement.get('num_items', 0)}",
        f"- Modal number of annotators: {agreement.get('modal_num_annotators', '—')}",
        f"- Overall Fleiss' kappa: **{_fmt(kappa)}**",
        "",
        "| module | Fleiss' kappa |",
        "|---|---|",
    ]
    lines += [f"| {m} | {_fmt(k)} |" for m, k in per_mod.items()]
    lines += ["", "| provider pair | raw agreement |", "|---|---|"]
    lines += [f"| {p} | {v} |" for p, v in pair.items()]
    sections.append("\n".join(lines) + "\n")

    # ------------------------------------------------------------------
    # 9. Example evidence
    # ------------------------------------------------------------------
    ex_lines = ["## 9. Example evidence (highest-confidence present labels)\n"]
    for module_id, grp in present.groupby("module_id"):
        top = grp.sort_values("mean_confidence", ascending=False).iloc[0]
        ex_lines.append(f"### {module_id} — `{top['paper_id']}`")
        if top.get("review_evidence"):
            ex_lines.append(f"> **Review**: {_clip(top['review_evidence'])}")
        if top.get("paper_evidence"):
            ex_lines.append(f"> **Paper**: {_clip(top['paper_evidence'])}")
        if top.get("rationale"):
            ex_lines.append(f"> **Rationale**: {_clip(top['rationale'])}")
        ex_lines.append("")
    sections.append("\n".join(ex_lines))

    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(sections), encoding="utf-8")
    logger.info("Analysis report written to %s", report_path)
    return report_path


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _review_vs_grounding(grp: pd.DataFrame) -> pd.Series:
    flagged = grp["review_flags_any"]
    label = grp["weak_label"]
    return pd.Series({
        "review_flagged": int(flagged.sum()),
        "flagged_and_present": int((flagged & (label == "present")).sum()),
        "flagged_not_grounded": int((flagged & (label != "present")).sum()),
        "present_unflagged": int((~flagged & (label == "present")).sum()),
        "unverifiable": int((label == "unverifiable").sum()),
    })


def _md_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    df = df.head(max_rows)
    try:
        return df.to_markdown(index=False) + "\n"
    except ImportError:  # tabulate not installed
        return "```\n" + df.to_string(index=False) + "\n```\n"


def _fmt(x: Any) -> str:
    return f"{x:.3f}" if isinstance(x, (int, float)) else "n/a"


def _clip(text: str, limit: int = 400) -> str:
    text = str(text).replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"


def load_agreement(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
