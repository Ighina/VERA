"""
Shared prompt construction and response parsing for all providers.

Two operations are supported:

1. Free-form error extraction (legacy): find zero or more errors.
2. Per-module weak labeling (main VERA pipeline): for EVERY taxonomy
   module, first check whether the peer review flags such an error, then
   check whether it is grounded in the paper, and emit a label
   present / absent / unverifiable with evidence quotes.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Truncation limits (characters).  Kept configurable at module level so
# the CLI can override them for models with smaller/larger contexts.
MAX_PAPER_CHARS = 60_000
MAX_REVIEW_CHARS = 20_000

VALID_LABELS = {"present", "absent", "unverifiable"}
VALID_SEVERITIES = {"fatal", "major", "minor", "cosmetic", ""}


def _format_taxonomy(taxonomy: List[Dict[str, Any]], *, verbose: bool = False) -> str:
    """Render taxonomy modules as a prompt block."""
    lines: List[str] = []
    for cat in taxonomy:
        lines.append(f"- **{cat['id']}** ({cat['name']}): {cat['description'].strip()}")
        if verbose:
            anchors = cat.get("anchor_benchmarks") or []
            if anchors:
                names = ", ".join(a.get("name", str(a)) if isinstance(a, dict) else str(a) for a in anchors)
                lines.append(f"  *Anchor benchmarks*: {names}")
            signals = cat.get("review_signals") or []
            if signals:
                lines.append("  *Typical review signals*: " + "; ".join(f'"{s}"' for s in signals))
        for ex in cat.get("examples", []):
            lines.append(f"  *Example*: {ex}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Legacy free-form extraction
# ---------------------------------------------------------------------------


def build_system_prompt(taxonomy: List[Dict[str, Any]]) -> str:
    """Build the system prompt for free-form error extraction."""
    tax_block = _format_taxonomy(taxonomy)

    return f"""You are an expert peer-review auditor. Your job is to read a scientific paper
and its peer reviews, then identify errors in the paper according to a fixed taxonomy.

## Error taxonomy

{tax_block}

## Instructions

1. Carefully read the entire paper text and the peer review(s).
2. For each category in the taxonomy, determine whether the paper contains any
   errors that match that category.  Use the review text as supporting evidence
   — reviewers may have already identified issues.
3. For each error you find, note:
   - The taxonomy category id
   - The specific section or paragraph in the paper where the error occurs
   - A clear rationale explaining why this qualifies as an error
4. Be rigorous: only flag genuine issues.  If you are unsure, do NOT flag.
5. If no errors from the taxonomy are present, return an empty list.

## Output format

Return a JSON object with a single key ``errors`` containing a list of error
objects.  Each error object MUST have these fields:

- ``error_type``: (string) the taxonomy category id
- ``error_name``: (string) the human-readable category name
- ``location``: (string) the section/paragraph in the paper
- ``rationale``: (string) why this qualifies as an error

If no errors found, return: {{"errors": []}}

Return ONLY the JSON object, nothing else."""


# ---------------------------------------------------------------------------
# Per-module weak-label annotation
# ---------------------------------------------------------------------------


def build_annotation_system_prompt(taxonomy: List[Dict[str, Any]]) -> str:
    """Build the system prompt for per-module weak labeling."""
    tax_block = _format_taxonomy(taxonomy, verbose=True)
    module_ids = ", ".join(cat["id"] for cat in taxonomy)

    return f"""You are an expert scientific-paper verification annotator. You will read a
(rejected) scientific paper together with its peer reviews. Your task is to
produce a weak label for EVERY error module in the taxonomy below, following a
strict two-stage procedure.

## Error-module taxonomy

{tax_block}

## Two-stage annotation procedure (apply to EACH module separately)

Stage 1 — Review scan: does any reviewer raise an issue matching this module?
  Record `review_flags` (true/false) and, if true, quote the most relevant
  review passage(s) in `review_evidence` (verbatim, possibly abridged with "...").

Stage 2 — Paper grounding: independently of the review, is an instance of this
  error type actually identifiable in the paper text itself?
  - If yes: label = "present". Quote or precisely describe the paper evidence
    in `paper_evidence` and give the section/paragraph in `location`.
  - If no evidence exists in the paper and nothing suggests the error:
    label = "absent".
  - If the review flags it (or you suspect it) but verification would require
    resources beyond the paper text — running code, checking external
    literature or datasets, examining figures not rendered in the text —
    label = "unverifiable". Explain what would be needed in `rationale`.

Important rules:
- Emit EXACTLY ONE annotation object per module, covering all of: {module_ids}.
- A review complaint alone is NOT sufficient for "present": reviewers can be
  wrong. "present" requires grounding in the paper itself (the review may guide
  where to look).
- Conversely, an error can be "present" even if no reviewer mentioned it.
- Be conservative: when torn between "present" and "absent", prefer "absent"
  unless the paper evidence is concrete; when torn because verification is
  impossible from the text, use "unverifiable".
- `severity` is one of fatal | major | minor | cosmetic when the label is
  "present" (or your best estimate when "unverifiable"); use "" when "absent".
- `confidence` is your subjective probability (0.0–1.0) that the label is correct.

## Output format

Return ONLY a JSON object of the form:

{{"annotations": [
  {{
    "module_id": "<taxonomy module id>",
    "review_flags": true,
    "review_evidence": "<quote from review, or empty string>",
    "label": "present" | "absent" | "unverifiable",
    "paper_evidence": "<quote/description from paper, or empty string>",
    "location": "<section/paragraph, or empty string>",
    "severity": "fatal" | "major" | "minor" | "cosmetic" | "",
    "rationale": "<one to three sentences>",
    "confidence": 0.0
  }},
  ...
]}}"""


def build_user_prompt(paper_text: str, review_text: str) -> str:
    """Build the user prompt containing the paper and review to analyse."""
    paper_section = _truncate(paper_text, MAX_PAPER_CHARS, "paper")
    review_section = _truncate(review_text, MAX_REVIEW_CHARS, "review")

    return f"""## Paper text

{paper_section}

## Peer review(s)

{review_section}

Apply the annotation procedure and return your answer as the JSON object
described in the instructions."""


def _truncate(text: str, limit: int, what: str) -> str:
    if len(text) <= limit:
        return text
    return (
        text[:limit]
        + f"\n\n[... {what} truncated at {limit} characters; "
        f"total length was {len(text)} characters ...]"
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------


def _extract_json(raw: str) -> Dict[str, Any] | None:
    """Best-effort extraction of a JSON object from an LLM response."""
    text = raw.strip()

    # Try to extract JSON from markdown code fences
    if "```json" in text:
        text = text.split("```json", 1)[1].split("```", 1)[0].strip()
    elif "```" in text:
        parts = text.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("{"):
                text = p
                break

    # Find the outermost JSON object
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def parse_response(raw: str, paper_id: str, provider_name: str) -> List[Dict[str, Any]]:
    """Parse a free-form extraction response into a list of error dicts."""
    data = _extract_json(raw)
    if data is None:
        return []

    errors = data.get("errors", [])
    if not isinstance(errors, list):
        return []

    results: List[Dict[str, Any]] = []
    for err in errors:
        if not isinstance(err, dict):
            continue
        results.append({
            "paper_id": paper_id,
            "provider": provider_name,
            "error_type": err.get("error_type", "unknown"),
            "error_name": err.get("error_name", "Unknown"),
            "location": err.get("location", ""),
            "rationale": err.get("rationale", ""),
            "confidence": _to_float(err.get("confidence", 1.0), 1.0),
        })

    return results


def parse_annotation_response(
    raw: str,
    paper_id: str,
    provider_name: str,
    taxonomy: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Parse a weak-label response into one dict per taxonomy module.

    Guarantees completeness: any module the model omitted or that failed
    validation is emitted as ``absent`` with confidence 0, so downstream
    aggregation always operates on a full paper × module grid.
    """
    modules = {cat["id"]: cat for cat in taxonomy}
    by_module: Dict[str, Dict[str, Any]] = {}

    data = _extract_json(raw) or {}
    annotations = data.get("annotations", [])
    if not isinstance(annotations, list):
        annotations = []

    for ann in annotations:
        if not isinstance(ann, dict):
            continue
        module_id = str(ann.get("module_id", ""))
        if module_id not in modules:
            logger.debug("%s: unknown module_id %r for %s", provider_name, module_id, paper_id)
            continue
        label = str(ann.get("label", "")).lower().strip()
        if label not in VALID_LABELS:
            logger.debug("%s: invalid label %r for %s/%s", provider_name, label, paper_id, module_id)
            continue
        severity = str(ann.get("severity", "")).lower().strip()
        if severity not in VALID_SEVERITIES:
            severity = ""
        by_module[module_id] = {
            "paper_id": paper_id,
            "provider": provider_name,
            "module_id": module_id,
            "module_name": modules[module_id]["name"],
            "label": label,
            "review_flags": bool(ann.get("review_flags", False)),
            "review_evidence": str(ann.get("review_evidence", "") or ""),
            "paper_evidence": str(ann.get("paper_evidence", "") or ""),
            "location": str(ann.get("location", "") or ""),
            "severity": severity,
            "rationale": str(ann.get("rationale", "") or ""),
            "confidence": max(0.0, min(1.0, _to_float(ann.get("confidence", 0.5), 0.5))),
        }

    # Fill in missing modules as low-confidence "absent"
    results: List[Dict[str, Any]] = []
    for module_id, cat in modules.items():
        if module_id in by_module:
            results.append(by_module[module_id])
        else:
            results.append({
                "paper_id": paper_id,
                "provider": provider_name,
                "module_id": module_id,
                "module_name": cat["name"],
                "label": "absent",
                "review_flags": False,
                "review_evidence": "",
                "paper_evidence": "",
                "location": "",
                "severity": "",
                "rationale": "No annotation returned by the model for this module.",
                "confidence": 0.0,
            })
    return results


def _to_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default
