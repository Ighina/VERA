"""
Prompts for auditing a single paper against a taxonomy.

The audit is the taxonomy-guided verification of :mod:`vera.wild` turned into a
product: one paper, one taxonomy, one or more models, a report at the end.  It
therefore reuses the shared pieces rather than restating them —

- ``ERROR_DEFINITION`` from :mod:`vera.wild.prompts`, verbatim, so an audit
  finding means exactly what a mined or verified finding means;
- the same record schema, so audit output is :class:`~vera.wild.schema.ErrorRecord`
  and every downstream stage (alignment, clustering, baseline mapping) accepts
  it unchanged.

Two things are added on top:

1. **The taxonomy is rendered as a full structured document**, not a one-line
   gloss per module.  Whatever the file provides — subtask, description,
   locus, evidence requirement, typical severity, review signals, examples — is
   put in front of the model, because the taxonomy is meant to be the guide the
   audit is conducted *by*.
2. **Module coverage is reported explicitly.**  The model states, per module,
   whether it found something, found nothing, or considers the module
   inapplicable to this paper.  Without it a silent module is ambiguous between
   "checked, clean" and "never looked at", and an audit whose clean bill of
   health cannot be distinguished from an omission is not worth much.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

from vera.providers.prompts import _extract_json
from vera.wild.prompts import (
    ERROR_DEFINITION,
    _KIND_GUIDANCE,
    _VERIFIABILITY_GUIDANCE,
    _marker,
    _record_schema,
    _truncate,
    parse_findings,
)

logger = logging.getLogger(__name__)

# Audits run on one paper at a time, so the budget can be far larger than the
# corpus stages'.  Overridable from the CLI (--max-paper-chars).
MAX_PAPER_CHARS = 250_000

# Per-module verdicts the model may return in `module_coverage`.
MODULE_VERDICTS = ("findings", "clean", "not_applicable")


# ---------------------------------------------------------------------------
# Rendering the taxonomy as a structured document
# ---------------------------------------------------------------------------


def format_taxonomy_document(taxonomy: List[Dict[str, Any]], *, name: str = "") -> str:
    """Render the taxonomy as the structured guide the audit is conducted by.

    Every field the taxonomy file happens to carry is rendered; the three
    taxonomies in ``config/`` differ in richness and none of them should be
    flattened to its ``description``.
    """
    lines: List[str] = []
    for i, module in enumerate(taxonomy, 1):
        lines.append(f"### {i}. {module.get('name', module['id'])}  (`{module['id']}`)")
        lines.append("")
        if module.get("subtask"):
            lines.append(f"**Check performed**: {_flow(module['subtask'])}")
        lines.append(f"**Counts as an error under this module**: {_flow(module.get('description', ''))}")

        tags = [
            f"{label}: `{module[key]}`"
            for key, label in (
                ("locus", "locus"),
                ("evidence_requirement", "evidence needed"),
                ("typical_severity", "typical severity"),
            )
            if module.get(key)
        ]
        if tags:
            lines.append(f"**Dimensions** — {'; '.join(tags)}")
        if module.get("inputs"):
            lines.append(f"**Look at**: {', '.join(str(x) for x in module['inputs'])}")
        for example in list(module.get("examples") or [])[:3]:
            lines.append(f"- *Example*: {example}")
        lines.append("")

    header = f"# Error taxonomy{f': {name}' if name else ''} ({len(taxonomy)} modules)\n"
    return header + "\n" + "\n".join(lines).rstrip()


def _flow(text: str) -> str:
    """Collapse a YAML block scalar into one paragraph."""
    return " ".join(str(text).split())


# ---------------------------------------------------------------------------
# The audit prompts
# ---------------------------------------------------------------------------


def build_audit_system_prompt(
    taxonomy: List[Dict[str, Any]],
    *,
    taxonomy_name: str = "",
) -> str:
    """System prompt: audit one paper module by module against *taxonomy*."""
    module_ids = ", ".join(f"`{m['id']}`" for m in taxonomy)

    return f"""You are auditing a scientific paper for factual errors, working from a fixed
taxonomy of error types. Your job is to find what is **wrong**, not to judge
whether the paper deserves to be published.

{ERROR_DEFINITION}

{format_taxonomy_document(taxonomy, name=taxonomy_name)}

## How to conduct the audit

Work through the taxonomy **module by module, in order**. For each module, read
the paper with that module's check in mind and ask only its question — sweeping
the paper once per module is what makes an audit an audit rather than an
impression.

For every module, report one entry in `module_coverage`:

- `findings` — you identified at least one error of this type (report them in
  `findings` with this `module_id`);
- `clean` — you applied the check and found nothing;
- `not_applicable` — the module cannot apply to this paper (it concerns
  material this paper does not contain, or evidence this text does not carry,
  such as a check that needs the rendered images or the released code).

Every module id must appear exactly once in `module_coverage`: {module_ids}.

Rules for the findings themselves:

1. **Audit, not review.** Do not report that the work is unoriginal,
   unimportant, narrow or badly written. Those are non-error objections and do
   not belong in this output at all.
2. **Ground every finding in the paper.** `evidence` must be a verbatim quote
   from the paper (abridge long spans with "..."), and `location` must say
   where it is — section, table, figure or equation. If you cannot quote the
   text that is wrong, do not report it.
3. **Be specific.** "The evaluation is flawed" is not a finding; "Table 3
   reports test accuracy for a model selected on the test set, per §4.2" is.
4. **Do not manufacture findings.** An audit that reports nothing is a
   legitimate and often correct outcome. Precision matters far more than
   volume: one solid finding is worth more than five speculative ones.
5. **Internal inconsistencies are the highest-value findings** — text against
   table, abstract against results, method against pseudocode, one section
   against another. Look for them deliberately; they are settleable from the
   paper alone.
6. If you find a genuine error that fits **no** module, report it with
   `module_id`: `"none"`. Do not force it into an ill-fitting module and do not
   drop it — errors outside the taxonomy are a result in their own right.
7. Report something you suspect but cannot settle from the text only if the
   suspicion is concrete and locatable; mark its `verifiability` as `external`
   or `computational` and lower its `confidence` accordingly.
8. `confidence` is your subjective probability that an expert who checked would
   agree this is a genuine error.

{_KIND_GUIDANCE} Fill it in even though you are also tagging a module.

{_VERIFIABILITY_GUIDANCE}

## Output format

Return ONLY this JSON object. An empty `findings` list is valid;
`module_coverage` is never empty.

{_audit_schema()}{_marker('audit')}"""


def _audit_schema() -> str:
    """The findings schema, extended with the per-module coverage block."""
    findings = _record_schema(include_module=True, source_label="paper")
    coverage = f"""  "module_coverage": [
    {{
      "module_id": "<taxonomy module id>",
      "verdict": "{' | '.join(MODULE_VERDICTS)}",
      "note": "<one short sentence: what you checked, or why it does not apply>"
    }}
  ]"""
    # Splice the coverage block into the findings object rather than nesting a
    # second object, so the response stays one flat JSON payload.
    return findings.rstrip().rstrip("}").rstrip() + ",\n" + coverage + "\n}"


def build_audit_user_prompt(
    paper_text: str,
    *,
    paper_title: str = "",
    max_chars: int = 0,
) -> str:
    """User prompt carrying the paper under audit."""
    header = f"**Title**: {paper_title}\n\n" if paper_title else ""
    paper = _truncate(paper_text, max_chars or MAX_PAPER_CHARS, "paper")
    return f"""## Paper under audit

{header}{paper}

Audit this paper against the taxonomy and return the JSON object described in
the instructions: the errors you found, and your per-module coverage."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_audit_response(
    raw: str,
    *,
    paper_id: str,
    extractor: str,
    taxonomy: List[Dict[str, Any]],
    metadata: Dict[str, Any] | None = None,
) -> Tuple[List[Any], List[Dict[str, str]]]:
    """Parse an audit response into ``(records, module_coverage)``.

    Coverage is completed for every module: a module the model failed to report
    on is recorded as ``unreported`` rather than silently assumed clean —
    the whole point of the coverage block is that omission stays visible.
    """
    records = parse_findings(
        raw,
        paper_id=paper_id,
        source="paper",
        source_id="paper",
        extractor=extractor,
        condition="audit",
        metadata=metadata,
    )
    # The audit asks only for errors; a stray non-error objection is dropped
    # rather than silently counted as a defect.
    dropped = [r for r in records if not r.is_error]
    if dropped:
        logger.debug("%s/%s: dropped %d non-error item(s)", paper_id, extractor, len(dropped))
    records = [r for r in records if r.is_error]

    known = {m["id"] for m in taxonomy}
    reported: Dict[str, Dict[str, str]] = {}
    data = _extract_json(raw) or {}
    for entry in data.get("module_coverage") or []:
        if not isinstance(entry, dict):
            continue
        module_id = str(entry.get("module_id", "") or "").strip()
        if module_id not in known:
            continue
        verdict = str(entry.get("verdict", "") or "").lower().strip()
        if verdict not in MODULE_VERDICTS:
            verdict = "clean"
        reported[module_id] = {
            "module_id": module_id,
            "verdict": verdict,
            "note": str(entry.get("note", "") or "").strip(),
        }

    found = {r.module_id for r in records}
    coverage: List[Dict[str, str]] = []
    for module in taxonomy:
        module_id = module["id"]
        entry = reported.get(module_id)
        if entry is None:
            entry = {"module_id": module_id, "verdict": "unreported",
                     "note": "The model returned no coverage entry for this module."}
        # A module with findings is `findings`, whatever the model wrote.
        if module_id in found:
            entry = {**entry, "verdict": "findings"}
        coverage.append(entry)
    return records, coverage
