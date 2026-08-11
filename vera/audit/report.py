"""
Writing an audit up.

Four artefacts per audited paper, in ``<output>/audit/<paper_id>/``:

    report.md      the human-readable audit
    audit.json     the whole result, including per-model coverage
    findings.jsonl one ErrorRecord per line — the same schema the corpus
                   stages emit, so audit findings can be fed straight into
                   alignment, clustering or baseline mapping
    raw/<model>.txt the unparsed model replies, for debugging a bad run

The report is organised by taxonomy module rather than by model, because the
question a reader has is "what is wrong with this paper", not "what did GPT
say".  Which models found a given error appears on the finding itself.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List

from vera.audit.pipeline import SEVERITY_ORDER, AuditResult
from vera.wild.schema import ErrorRecord

logger = logging.getLogger(__name__)

VERDICT_SYMBOL = {
    "findings": "findings",
    "clean": "clean",
    "not_applicable": "n/a",
    "unreported": "**unreported**",
}


def write_audit(
    result: AuditResult,
    output_dir: str | Path,
    taxonomy: List[Dict[str, Any]],
) -> Path:
    """Write every artefact for one audit. Returns the path of ``report.md``."""
    out = Path(output_dir) / "audit" / _slug(result.paper_id)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "audit.json", "w", encoding="utf-8") as fh:
        json.dump(result.to_dict(), fh, indent=2, ensure_ascii=False, default=str)

    with open(out / "findings.jsonl", "w", encoding="utf-8") as fh:
        for finding in result.findings:
            fh.write(json.dumps(finding.to_dict(), ensure_ascii=False) + "\n")

    raw_dir = out / "raw"
    for audit in result.audits:
        if not audit.raw:
            continue
        raw_dir.mkdir(exist_ok=True)
        (raw_dir / f"{_slug(audit.provider)}.txt").write_text(audit.raw, encoding="utf-8")

    report_path = out / "report.md"
    report_path.write_text(render_report(result, taxonomy), encoding="utf-8")
    logger.info("Audit written to %s", out)
    return report_path


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_report(result: AuditResult, taxonomy: List[Dict[str, Any]]) -> str:
    modules = {m["id"]: m for m in taxonomy}
    findings = result.findings
    by_module: Dict[str, List[ErrorRecord]] = {}
    for finding in findings:
        by_module.setdefault(finding.module_id or "none", []).append(finding)

    lines: List[str] = [
        f"# Audit — {result.paper_title or result.paper_id}",
        "",
        f"- **Paper**: `{result.paper_id}`"
        + (f" ({result.source_path})" if result.source_path else ""),
        f"- **Taxonomy**: `{result.taxonomy_name}` ({len(taxonomy)} modules)",
        f"- **Models**: {', '.join(f'`{a.provider}`' for a in result.audits) or '(none)'}",
        f"- **Paper length**: {result.n_chars:,} characters",
        f"- **Run**: {result.timestamp} ({result.elapsed_s:.0f}s)",
        "",
    ]

    failed = [a for a in result.audits if not a.ok]
    if failed:
        lines += [
            "> **Incomplete audit.** "
            + "; ".join(f"`{a.provider}` — {a.error}" for a in failed)
            + ". The findings below come from the remaining models only.",
            "",
        ]

    # ---- Summary -----------------------------------------------------
    severities = {s: 0 for s in ("fatal", "major", "minor", "cosmetic", "")}
    for finding in findings:
        severities[finding.severity if finding.severity in severities else ""] += 1
    corroborated = [c for c in result.consensus if c.n_providers > 1]

    summary = (
        f"**{len(findings)} finding(s)** reported across "
        f"{len(result.ok_providers)} model(s)"
    )
    if result.consensus:
        summary += (
            f"; {len(result.consensus)} distinct after cross-model alignment, "
            f"of which **{len(corroborated)}** were found by more than one model."
        )
    else:
        summary += "."

    lines += [
        "## Summary",
        "",
        summary,
        "",
        "| Severity | Findings |",
        "| --- | ---: |",
    ]
    for severity in ("fatal", "major", "minor", "cosmetic"):
        lines.append(f"| {severity} | {severities[severity]} |")
    if severities[""]:
        lines.append(f"| (unstated) | {severities['']} |")
    lines.append("")
    if result.consensus_note:
        lines += [f"*{result.consensus_note}*", ""]

    # ---- Corroborated findings ---------------------------------------
    if corroborated:
        lines += [
            "## Corroborated findings",
            "",
            "Errors that more than one model reported independently — the "
            "highest-prior-probability items in this audit.",
            "",
            "| Models | Severity | Module | Finding | Location |",
            "| ---: | --- | --- | --- | --- |",
        ]
        for group in corroborated:
            lines.append(
                f"| {group.n_providers} | {group.severity or '—'} "
                f"| {', '.join(f'`{m}`' for m in group.module_ids) or '—'} "
                f"| {_cell(group.representative)} | {_cell(group.location) or '—'} |"
            )
        lines.append("")

    # ---- Findings by module ------------------------------------------
    lines += ["## Findings by module", ""]
    if not findings:
        lines += ["No errors were reported by any model.", ""]

    ordered_ids = [m["id"] for m in taxonomy] + (["none"] if "none" in by_module else [])
    for module_id in ordered_ids:
        module_findings = by_module.get(module_id, [])
        if not module_findings:
            continue
        module = modules.get(module_id)
        title = module["name"] if module else "Outside the taxonomy"
        lines += [f"### {title} (`{module_id}`) — {len(module_findings)} finding(s)", ""]
        for finding in sorted(
            module_findings,
            key=lambda f: (SEVERITY_ORDER.get(f.severity, 4), -f.confidence),
        ):
            lines += _render_finding(finding, result)
    lines.append("")

    # ---- Module coverage ---------------------------------------------
    lines += [
        "## Module coverage",
        "",
        "What each model did with each module. `unreported` means the model "
        "never said — treat that module as unchecked for that model, not clean.",
        "",
    ]
    ok_audits = [a for a in result.audits if a.module_coverage]
    header = "| Module | " + " | ".join(f"`{a.provider}`" for a in ok_audits) + " |"
    lines += [header, "| --- |" + " --- |" * len(ok_audits)]
    for module in taxonomy:
        cells = []
        for audit in ok_audits:
            entry = next(
                (c for c in audit.module_coverage if c["module_id"] == module["id"]), None
            )
            cells.append(VERDICT_SYMBOL.get(entry["verdict"], entry["verdict"]) if entry else "—")
        lines.append(f"| `{module['id']}` | " + " | ".join(cells) + " |")
    lines.append("")

    notes = [
        (audit.provider, entry)
        for audit in ok_audits
        for entry in audit.module_coverage
        if entry["verdict"] == "not_applicable" and entry.get("note")
    ]
    if notes:
        lines += ["**Modules reported as not applicable**", ""]
        for provider, entry in notes:
            lines.append(f"- `{entry['module_id']}` ({provider}): {entry['note']}")
        lines.append("")

    # ---- Per-model summary -------------------------------------------
    lines += [
        "## Per-model summary",
        "",
        "| Model | Status | Findings | Time |",
        "| --- | --- | ---: | ---: |",
    ]
    for audit in result.audits:
        status = "ok" if audit.ok else f"failed — {audit.error}"
        lines.append(
            f"| `{audit.provider}` | {status} | {len(audit.findings)} | {audit.elapsed_s:.0f}s |"
        )
    lines.append("")

    return "\n".join(lines)


def _render_finding(finding: ErrorRecord, result: AuditResult) -> List[str]:
    """One finding as a markdown block."""
    group = next(
        (c for c in result.consensus if finding.error_id in c.error_ids), None
    )
    others = [p for p in (group.providers if group else []) if p != finding.extractor]

    header = f"**{finding.claim.strip()}**"
    lines = [header, ""]
    meta = [
        f"severity: {finding.severity or 'unstated'}",
        f"confidence: {finding.confidence:.2f}",
        f"verifiability: {finding.verifiability or 'unstated'}",
        f"reported by: `{finding.extractor}`"
        + (f" (also {', '.join(f'`{o}`' for o in others)})" if others else ""),
    ]
    if finding.location:
        meta.insert(0, f"location: {finding.location}")
    lines.append("*" + " · ".join(meta) + "*")
    lines.append("")
    if finding.description:
        lines += [finding.description.strip(), ""]
    if finding.evidence:
        lines += ["> " + finding.evidence.strip().replace("\n", "\n> "), ""]
    if finding.error_kind:
        lines += [f"`{finding.error_kind}`", ""]
    return lines


def _cell(text: str) -> str:
    """Make a string safe for a markdown table cell."""
    return re.sub(r"\s+", " ", (text or "").replace("|", "\\|")).strip()


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "paper"
