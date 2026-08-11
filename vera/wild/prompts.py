"""
Prompts for taxonomy-free ("in the wild") error extraction, alignment,
taxonomy induction and baseline mapping.

Design rules, all of which exist to keep the experiments commensurable:

1. **One definition of "error", used verbatim everywhere.**  ``ERROR_DEFINITION``
   below is spliced into the mining prompt, the wild prompt and the guided
   prompt.  If the three conditions disagreed about what an error is, their
   coverage numbers would not be comparable and E1/E2 would be meaningless.
2. **One output schema across conditions.**  ``mine``, ``wild`` and ``guided``
   all emit the same record fields (``guided`` adds ``module_id``), so the only
   difference between conditions is the *information given to the model*.
3. **A machine-readable task marker.**  Every system prompt ends with
   ``[VERA-TASK: <name>]`` so the offline mock provider can dispatch on it and
   the entire pipeline runs with no API keys.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, Iterable, List, Optional

from vera.providers.prompts import _extract_json, _truncate
from vera.wild.schema import OBJECTION_KINDS, SEVERITIES, VERIFIABILITIES

logger = logging.getLogger(__name__)

# Truncation limits (characters); overridable from the CLI.
MAX_PAPER_CHARS = 60_000
MAX_REVIEW_CHARS = 20_000

TASK_MARKER = "[VERA-TASK: {name}]"


def _marker(name: str) -> str:
    return "\n\n" + TASK_MARKER.format(name=name)


# ---------------------------------------------------------------------------
# The shared definition of "error" (REVISED_PLAN.md §1.2)
# ---------------------------------------------------------------------------

ERROR_DEFINITION = """\
## What counts as an ERROR

An **error** is a defect that makes some specific statement in the paper
**wrong, unsupported, or internally inconsistent** — such that a well-informed
reader would have to conclude "this, as written, is not correct". An error is
*truth-apt*: one could in principle settle it by pointing at the paper itself,
or at the code, the data, or the external literature.

A **non-error objection** is a judgement about the paper's *value or
presentation* that could be granted in full while every statement in the paper
remains true. Insufficient novelty, limited significance or impact, narrow
scope, experiments that are missing (but not contradicted), weak writing, poor
framing, or "not a fit for this venue" are all non-error objections, however
strongly they are expressed and however decisive they were for the outcome.

Apply these boundary rules literally:

| Objection | Verdict |
|---|---|
| "Table 2 does not show the claimed +3 BLEU" | ERROR — truth-apt, settled by the paper |
| "The baselines are outdated / weak choices" | NON-ERROR — a judgement about choice |
| "Baselines are tuned unfairly, so Table 2's comparison is invalid" | ERROR — a reported comparison is wrong |
| "This is not novel; see [X]" | NON-ERROR — novelty is a value judgement |
| "The paper claims to be the first, but [X] did this in 2019" | ERROR — a factual priority claim is false |
| "More datasets would strengthen the paper" | NON-ERROR — an additive wish |
| "The generalisation conclusion does not follow from one dataset" | ERROR — a stated conclusion is unsupported |
| "Section 3 is unclear" | NON-ERROR — presentation |
| "Section 3 contradicts Section 5" | ERROR — internal inconsistency |

Severity is irrelevant to this distinction: a trivial arithmetic slip is an
error; a devastating objection to the paper's importance is not. Do not let the
strength of an objection, or the fact that the paper was rejected, push a
non-error into the error class."""


# The record schema shared by mine / wild / guided.
def _record_schema(*, include_module: bool = False, source_label: str = "review") -> str:
    module_line = (
        '\n    "module_id": "<id of the single best-matching taxonomy module, '
        'or \\"none\\" if no module fits>",'
        if include_module else ""
    )
    return f"""{{
  "findings": [
    {{
      "claim": "<ONE sentence stating the error: what is wrong, and where>",
      "description": "<1-3 sentences of detail: what the paper says, and why that is wrong>",
      "location": "<section / table / figure / equation the error lives in, or empty>",
      "evidence": "<VERBATIM quote from the {source_label} supporting this item>",
      "error_kind": "<YOUR OWN short label for this kind of error, 2-5 words, lowercase>",
      "is_error": true,
      "objection_kind": "<only when is_error is false: one of {', '.join(OBJECTION_KINDS)}>",
      "severity": "<{' | '.join(s for s in SEVERITIES if s)}>",
      "verifiability": "<{' | '.join(v for v in VERIFIABILITIES if v)}>",{module_line}
      "confidence": 0.0
    }}
  ]
}}"""


_KIND_GUIDANCE = """\
`error_kind` is deliberately free text and must be **your own** description of
the error type, not a label from any fixed list. Be specific and descriptive
("test set leaked into pretraining", "gradient derivation drops a term") rather
than generic ("methodological error"). These labels are later clustered to
induce a taxonomy, so consistency of *wording within your own output* is
useful, but do not force distinct errors into a shared label."""

_VERIFIABILITY_GUIDANCE = """\
`verifiability` records what settling the item would take: `internal` (the
paper text alone suffices), `external` (needs other literature or a dataset),
`computational` (needs running code or reproducing an experiment)."""


# ---------------------------------------------------------------------------
# 1. Mining: one reviewer's text -> the errors THAT REVIEWER reported
# ---------------------------------------------------------------------------


def build_mining_system_prompt() -> str:
    """System prompt for extracting reported errors from a single review."""
    return f"""You are an expert research-methods analyst. You will read **one peer review**
of a scientific paper and extract, faithfully, the concrete objections that
reviewer raised — separating genuine errors from non-error objections.

{ERROR_DEFINITION}

## Your task

Go through the review and emit one item per distinct objection the reviewer
actually makes, including the non-error ones (set `is_error` to false and fill
`objection_kind`). Both classes matter: the ratio between them is a measurement.

Rules — read these carefully, they are what makes the extraction usable:

1. **Report, do not adjudicate.** You are recording what this reviewer claimed,
   not deciding whether they were right. A reviewer's mistaken complaint is
   still an item, extracted as they stated it.
2. **Never invent.** If the reviewer did not raise it, it does not appear. Do
   not add errors you notice yourself; do not extrapolate a vague complaint
   into a specific one.
3. **Every item needs a verbatim `evidence` quote from the review.** Copy the
   reviewer's words exactly (abridge long spans with "..."). An item without a
   quote that supports it is a fabrication.
4. **One objection per item.** Split a paragraph raising three distinct
   problems into three items. Merge repetitions of the same point (including a
   point restated in the summary and again in the weaknesses) into one item.
5. **Ignore everything that is not an objection**: praise, summaries of the
   paper, questions asking for clarification that assert no defect,
   administrative remarks, and the recommendation/score itself.
6. A question can encode an objection ("How is this not leaking the test set?")
   — extract it as the objection it implies, with the question as evidence.
7. `confidence` is how confident you are that you have correctly captured and
   classified this reviewer's point — not how confident the reviewer sounded.

{_KIND_GUIDANCE}

{_VERIFIABILITY_GUIDANCE}

## Output format

Return ONLY this JSON object (an empty `findings` list is a valid answer):

{_record_schema(source_label="review")}{_marker('mine')}"""


def build_mining_user_prompt(
    review_text: str,
    *,
    paper_title: str = "",
    paper_abstract: str = "",
) -> str:
    """User prompt for mining: one review, plus minimal paper context.

    Title and abstract are included so the reviewer's shorthand is
    interpretable; the paper body is deliberately withheld so the model cannot
    start verifying, which would blur the mine/wild distinction.
    """
    context = ""
    if paper_title or paper_abstract:
        context = f"""## Paper under review (context only — do NOT verify it)

**Title**: {paper_title}

**Abstract**: {paper_abstract}

"""
    review = _truncate(review_text, MAX_REVIEW_CHARS, "review")
    return f"""{context}## The review to extract from

{review}

Extract this reviewer's objections as the JSON object described in the
instructions."""


# ---------------------------------------------------------------------------
# 2. Wild verification: the paper only, no taxonomy, no reviews
# ---------------------------------------------------------------------------


def build_wild_verification_system_prompt() -> str:
    """System prompt for taxonomy-free verification of a paper."""
    return f"""You are an expert reviewer performing **verification** of a scientific paper:
your job is to find things that are *wrong*, not to judge whether the paper is
worth publishing.

{ERROR_DEFINITION}

## Your task

Read the paper and report every error you can identify and substantiate. There
is **no list of error types** — report whatever you actually find, in whatever
terms fit it.

Rules:

1. **Verification, not review.** Do not report that the work is unoriginal,
   unimportant, narrow, or badly written. Those are non-error objections and do
   not belong in your output at all in this task.
2. **Ground every item in the paper.** `evidence` must be a verbatim quote from
   the paper (abridged with "..." if long) and `location` must say where it is.
   If you cannot quote the text that is wrong, do not report it.
3. **Be specific.** "The evaluation is flawed" is not a finding; "Table 3
   reports test accuracy for a model selected on the test set, per §4.2" is.
4. **Do not manufacture findings.** Reporting zero errors is a legitimate and
   sometimes correct answer. Precision matters more than volume here.
5. Report an item you *suspect* but cannot settle from the text only if the
   suspicion is concrete and locatable; mark it `verifiability`: `external` or
   `computational` and lower its `confidence` accordingly.
6. Internal inconsistencies between sections, between text and tables, and
   between claims and results are the highest-value findings — look for them
   deliberately.
7. `confidence` is your subjective probability that an expert would agree this
   is a genuine error.

{_KIND_GUIDANCE}

{_VERIFIABILITY_GUIDANCE}

## Output format

Return ONLY this JSON object (`is_error` is always true in this task; an empty
`findings` list is a valid answer):

{_record_schema(source_label="paper")}{_marker('wild')}"""


def build_verification_user_prompt(paper_text: str, *, paper_title: str = "") -> str:
    header = f"**Title**: {paper_title}\n\n" if paper_title else ""
    paper = _truncate(paper_text, MAX_PAPER_CHARS, "paper")
    return f"""## Paper

{header}{paper}

Verify the paper and return your findings as the JSON object described in the
instructions."""


# ---------------------------------------------------------------------------
# 3. Guided verification: the paper plus a pre-defined baseline taxonomy
# ---------------------------------------------------------------------------


def format_taxonomy(taxonomy: List[Dict[str, Any]], *, verbose: bool = True) -> str:
    """Render baseline taxonomy modules for a prompt."""
    lines: List[str] = []
    for cat in taxonomy:
        lines.append(f"- **{cat['id']}** ({cat['name']}): {str(cat.get('description', '')).strip()}")
        if verbose:
            for ex in list(cat.get("examples") or [])[:2]:
                lines.append(f"  *Example*: {ex}")
    return "\n".join(lines)


def build_guided_verification_system_prompt(taxonomy: List[Dict[str, Any]]) -> str:
    """Taxonomy-conditioned counterpart of the wild prompt.

    Identical to :func:`build_wild_verification_system_prompt` except that the
    model is given a fixed taxonomy and must tag each finding with a module.
    The comparison of the two conditions is the experiment (§E2): does the
    taxonomy help, or does it act as a blinker?
    """
    return f"""You are an expert reviewer performing **verification** of a scientific paper
against a fixed taxonomy of error types: your job is to find things that are
*wrong*, not to judge whether the paper is worth publishing.

{ERROR_DEFINITION}

## Error taxonomy

{format_taxonomy(taxonomy)}

## Your task

Work through the taxonomy and report every error you can identify and
substantiate in the paper, tagging each with the `module_id` of the module it
belongs to.

Rules:

1. **Verification, not review.** Do not report unoriginality, low importance,
   narrow scope or poor writing; those are non-error objections.
2. **Ground every item in the paper.** `evidence` must be a verbatim quote and
   `location` must say where it is.
3. **Be specific**, and do not manufacture findings — an empty list is a
   legitimate answer, and so is a taxonomy module with nothing under it.
4. If you find a genuine error that fits **no** module, still report it with
   `module_id`: `"none"`. Do not force it into an ill-fitting module, and do
   not drop it.
5. `confidence` is your subjective probability that an expert would agree this
   is a genuine error.

{_KIND_GUIDANCE} Fill it in even though you are also tagging a module: the two
are compared against each other later.

{_VERIFIABILITY_GUIDANCE}

## Output format

Return ONLY this JSON object (`is_error` is always true in this task):

{_record_schema(include_module=True, source_label="paper")}{_marker('guided')}"""


# ---------------------------------------------------------------------------
# 4. Alignment judge: are these two reported errors the same error?
# ---------------------------------------------------------------------------


def build_matching_system_prompt() -> str:
    return """You are matching two sets of reported errors about the SAME scientific paper,
produced by different sources (different reviewers, or different automatic
verifiers). Decide which items in set A and set B refer to the same underlying
defect in the paper.

Two items are the **same** error when they point at the same defect in the same
place, even if worded very differently or at different levels of detail
("Table 2's numbers are inconsistent with the abstract" and "the abstract
overstates the BLEU gain relative to Table 2" are the same error).

Two items are **related** when they concern the same location or the same
mechanism but are distinguishable defects ("no error bars in Table 2" and
"the 0.2-point gain in Table 2 is within noise"). Use `related` sparingly and
never as a hedge for a genuine `same`.

Otherwise they are **different**, including when both are instances of the same
general category but concern different parts of the paper. Sharing a category
is NOT sameness.

Rules:
- Each item may appear in at most one `same` pair. Choose the best counterpart.
- Do not match on generic similarity of wording; match on the defect.
- Items with no counterpart are simply omitted; a large unmatched remainder is
  an expected and informative outcome, not a failure.

Return ONLY:

{"pairs": [{"a_id": "<id from set A>", "b_id": "<id from set B>",
            "verdict": "same" | "related", "rationale": "<one short sentence>",
            "confidence": 0.0}]}

[VERA-TASK: match]"""


def build_matching_user_prompt(
    set_a: List[Dict[str, str]],
    set_b: List[Dict[str, str]],
    *,
    label_a: str = "A",
    label_b: str = "B",
) -> str:
    def render(items: List[Dict[str, str]]) -> str:
        if not items:
            return "(empty)"
        return "\n".join(
            f"- [{it['id']}] {it['text']}"
            + (f"  (location: {it['location']})" if it.get("location") else "")
            for it in items
        )

    return f"""## Set A — {label_a}

{render(set_a)}

## Set B — {label_b}

{render(set_b)}

Return the matched pairs as the JSON object described in the instructions."""


# ---------------------------------------------------------------------------
# 5. LLM-judge taxonomy induction (induce -> merge -> assign)
# ---------------------------------------------------------------------------


def build_induction_system_prompt(*, target_min: int = 4, target_max: int = 12) -> str:
    return f"""You are inducing an error taxonomy **from data**. You will be given a batch of
errors that were actually reported about scientific papers, and you must group
them into candidate categories.

This is bottom-up: there is no taxonomy to fit the data into. Let the batch
determine the categories, including categories nobody would have thought to
predefine.

Rules:
- Propose between {target_min} and {target_max} categories for this batch.
- A category is defined by a **discriminating criterion**: a rule a third party
  could apply to decide membership, not a vague theme. "Errors where a stated
  numeric result contradicts the table it cites" is a criterion; "results
  problems" is not.
- Group by **what kind of defect it is**, not by the paper's subject area, not
  by severity, and not by which section it appears in.
- Every error id in the batch must be assigned to exactly one category.
- If an item genuinely fits nothing, put it in a category with id `other`, but
  keep `other` small — a large `other` means your categories are too narrow.
- Prefer categories that would generalise to other papers over one-off buckets.

Return ONLY:

{{"categories": [{{"id": "<snake_case_id>", "name": "<short name>",
                  "criterion": "<the membership rule, one or two sentences>",
                  "member_ids": ["<error id>", "..."]}}]}}

[VERA-TASK: induce]"""


def build_induction_user_prompt(items: List[Dict[str, str]]) -> str:
    rendered = "\n".join(f"- [{it['id']}] {it['text']}" for it in items)
    return f"""## Reported errors ({len(items)} items)

{rendered}

Induce candidate categories and assign every id, as the JSON object described
in the instructions."""


def build_merge_system_prompt(*, target_min: int = 8, target_max: int = 20) -> str:
    return f"""You are consolidating candidate error categories that were induced
independently from different batches of the same corpus. Different batches will
have proposed the same category under different names, and will have split or
merged distinctions inconsistently.

Produce a single consolidated taxonomy of between {target_min} and {target_max}
categories.

Rules:
- Merge candidates that share a membership criterion, even when named very
  differently; give the merged category the clearest name and a criterion that
  covers exactly the union.
- Split a candidate only when its criterion visibly covers two unrelated defect
  types that other batches kept apart.
- Keep the taxonomy **flat**, but record for each category a `parent` field
  when it is clearly a special case of another category (empty string if not) —
  this gives a shallow hierarchy without forcing one.
- Keep exactly one `other` category for genuinely unclassifiable errors.
- Every consolidated category must list the candidate ids it absorbed in
  `absorbed`, so the mapping is auditable.
- Categories are defined by the data you were given. Do not add categories that
  no candidate supports, however canonical they seem.

Return ONLY:

{{"taxonomy": [{{"id": "<snake_case_id>", "name": "<short name>",
                "criterion": "<membership rule>", "parent": "<id or empty>",
                "absorbed": ["<candidate id>", "..."]}}]}}

[VERA-TASK: merge]"""


def build_merge_user_prompt(candidates: List[Dict[str, Any]]) -> str:
    lines = []
    for c in candidates:
        lines.append(
            f"- [{c['id']}] {c.get('name', '')} (n={c.get('size', '?')}): "
            f"{c.get('criterion', '')}"
        )
        for ex in list(c.get("examples") or [])[:2]:
            lines.append(f"    e.g. {ex}")
    return f"""## Candidate categories from all batches ({len(candidates)} candidates)

{chr(10).join(lines)}

Consolidate them as the JSON object described in the instructions."""


def build_assignment_system_prompt(taxonomy: List[Dict[str, Any]]) -> str:
    rendered = "\n".join(
        f"- **{c['id']}** ({c.get('name', '')}): {c.get('criterion', '')}"
        for c in taxonomy
    )
    return f"""You are assigning reported errors to a fixed, previously induced taxonomy.

## Taxonomy

{rendered}

Rules:
- Assign each error to exactly one category, by applying the category's
  membership criterion — not by surface similarity of wording.
- Use `other` when no criterion applies. Do not stretch a criterion to fit;
  a well-populated `other` is a finding about the taxonomy, not a mistake.
- `confidence` is your probability that a careful second annotator applying the
  same criteria would choose the same category.
- Every id you are given must appear exactly once in your answer.

Return ONLY:

{{"assignments": [{{"error_id": "<id>", "category_id": "<taxonomy id or other>",
                   "confidence": 0.0}}]}}

[VERA-TASK: assign]"""


def build_assignment_user_prompt(items: List[Dict[str, str]]) -> str:
    rendered = "\n".join(f"- [{it['id']}] {it['text']}" for it in items)
    return f"""## Errors to assign ({len(items)} items)

{rendered}

Return the assignments as the JSON object described in the instructions."""


# ---------------------------------------------------------------------------
# 6. Naming an embedding-derived cluster
# ---------------------------------------------------------------------------


def build_cluster_labeling_system_prompt() -> str:
    return """You will be shown the representative members of a cluster of reported errors
that was produced by an automatic clustering algorithm over text embeddings.
Name the cluster and state what it is.

Rules:
- The `criterion` must be a membership rule that could be applied by someone
  who has not seen these examples — the same standard as a hand-written
  taxonomy entry.
- Describe the cluster that is actually there, including when it is incoherent.
  Set `coherent` to false and say so in `criterion` if the members do not share
  a defect type; an algorithm's cluster is not automatically a category, and
  reporting incoherence is more useful than inventing a label that papers over
  it.
- The name must be 2-6 words and describe the *defect type*, not the topic of
  the papers.

Return ONLY:

{"id": "<snake_case_id>", "name": "<2-6 words>",
 "criterion": "<membership rule, one or two sentences>",
 "coherent": true, "outliers": ["<id of any member that does not belong>"]}

[VERA-TASK: label_cluster]"""


def build_cluster_labeling_user_prompt(
    items: List[Dict[str, str]], *, cluster_size: int
) -> str:
    rendered = "\n".join(f"- [{it['id']}] {it['text']}" for it in items)
    return f"""## Cluster members ({len(items)} representatives of {cluster_size} total)

{rendered}

Name and characterise this cluster as the JSON object described in the
instructions."""


# ---------------------------------------------------------------------------
# 7. Mapping observed errors onto a pre-defined baseline taxonomy
# ---------------------------------------------------------------------------


def build_mapping_system_prompt(taxonomy: List[Dict[str, Any]], *, name: str = "baseline") -> str:
    return f"""You are testing the coverage of a pre-defined error taxonomy against errors
that were actually reported about scientific papers. For each error, decide
which module of the taxonomy covers it — or that none does.

## Taxonomy under test ({name})

{format_taxonomy(taxonomy, verbose=True)}

Rules — the point of this task is to measure the taxonomy's failures, so
be strict:

- Assign a module only when the error genuinely satisfies that module's
  description. Family resemblance is not coverage.
- Answer `"none"` whenever no module fits. Do NOT fall back to the most
  general-sounding module, and do not treat any catch-all module as a home for
  everything that fits nowhere: assign a catch-all only when the error matches
  its own stated description.
- If two or more modules fit equally well, name the best in `module_id` and
  list the others in `also_fits`. Ambiguity is a measurement, not a problem to
  resolve silently.
- `fit` grades how well the chosen module covers the error:
  `exact` (the module describes precisely this defect),
  `partial` (the module covers part of it, or covers it only loosely),
  `none` (nothing fits — `module_id` must then be `"none"`).
- Never assign based on the paper's topic or the error's severity.

Return ONLY:

{{"mappings": [{{"error_id": "<id>", "module_id": "<module id or none>",
                "fit": "exact" | "partial" | "none",
                "also_fits": ["<module id>", "..."],
                "rationale": "<one short sentence>", "confidence": 0.0}}]}}

[VERA-TASK: map_baseline]"""


def build_mapping_user_prompt(items: List[Dict[str, str]]) -> str:
    rendered = "\n".join(f"- [{it['id']}] {it['text']}" for it in items)
    return f"""## Reported errors to map ({len(items)} items)

{rendered}

Map each error onto the taxonomy as the JSON object described in the
instructions."""


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_findings(
    raw: str,
    *,
    paper_id: str,
    source: str,
    source_id: str,
    extractor: str,
    condition: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> List["Any"]:
    """Parse a mine/wild/guided response into :class:`ErrorRecord` objects.

    Malformed items are dropped with a debug log rather than raising: a
    provider returning junk for one paper must not abort a corpus run.
    """
    from vera.wild.schema import ErrorRecord

    data = _extract_json(raw) or {}
    findings = data.get("findings")
    if not isinstance(findings, list):
        if findings is not None:
            logger.debug("%s: 'findings' was not a list for %s", extractor, paper_id)
        return []

    records: List[ErrorRecord] = []
    for item in findings:
        if not isinstance(item, dict):
            continue
        claim = str(item.get("claim", "") or "").strip()
        if not claim:
            logger.debug("%s: finding without a claim for %s — dropped", extractor, paper_id)
            continue
        is_error = _to_bool(item.get("is_error", True), default=True)
        severity = str(item.get("severity", "") or "").lower().strip()
        if severity not in SEVERITIES:
            severity = ""
        verifiability = str(item.get("verifiability", "") or "").lower().strip()
        if verifiability not in VERIFIABILITIES:
            verifiability = ""
        module_id = str(item.get("module_id", "") or "").strip()
        if module_id.lower() == "none":
            module_id = "none"
        records.append(ErrorRecord(
            paper_id=paper_id,
            source=source,
            source_id=source_id,
            extractor=extractor,
            condition=condition,
            claim=claim,
            description=str(item.get("description", "") or "").strip(),
            location=str(item.get("location", "") or "").strip(),
            evidence=str(item.get("evidence", "") or "").strip(),
            error_kind=str(item.get("error_kind", "") or "").strip().lower(),
            is_error=is_error,
            objection_kind=(
                "" if is_error else str(item.get("objection_kind", "other") or "other").strip().lower()
            ),
            severity=severity,
            verifiability=verifiability,
            confidence=_clamp01(item.get("confidence", 0.5)),
            module_id=module_id,
            metadata=dict(metadata or {}),
        ))
    return records


def parse_pairs(raw: str) -> List[Dict[str, Any]]:
    """Parse an alignment-judge response."""
    data = _extract_json(raw) or {}
    pairs = data.get("pairs")
    if not isinstance(pairs, list):
        return []
    out: List[Dict[str, Any]] = []
    for p in pairs:
        if not isinstance(p, dict):
            continue
        a_id, b_id = str(p.get("a_id", "")), str(p.get("b_id", ""))
        verdict = str(p.get("verdict", "")).lower().strip()
        if not a_id or not b_id or verdict not in ("same", "related"):
            continue
        out.append({
            "a_id": a_id,
            "b_id": b_id,
            "verdict": verdict,
            "rationale": str(p.get("rationale", "") or ""),
            "confidence": _clamp01(p.get("confidence", 0.5)),
        })
    return out


def parse_categories(raw: str) -> List[Dict[str, Any]]:
    """Parse an induction response (per-batch candidate categories)."""
    data = _extract_json(raw) or {}
    cats = data.get("categories")
    if not isinstance(cats, list):
        return []
    out: List[Dict[str, Any]] = []
    for c in cats:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        members = c.get("member_ids")
        out.append({
            "id": _slug(str(c["id"])),
            "name": str(c.get("name", "") or c["id"]),
            "criterion": str(c.get("criterion", "") or ""),
            "member_ids": [str(m) for m in members] if isinstance(members, list) else [],
        })
    return out


def parse_taxonomy(raw: str) -> List[Dict[str, Any]]:
    """Parse a merge response (consolidated taxonomy)."""
    data = _extract_json(raw) or {}
    tax = data.get("taxonomy")
    if not isinstance(tax, list):
        return []
    out: List[Dict[str, Any]] = []
    for c in tax:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        absorbed = c.get("absorbed")
        out.append({
            "id": _slug(str(c["id"])),
            "name": str(c.get("name", "") or c["id"]),
            "criterion": str(c.get("criterion", "") or ""),
            "parent": _slug(str(c.get("parent", "") or "")),
            "absorbed": [str(a) for a in absorbed] if isinstance(absorbed, list) else [],
        })
    return out


def parse_assignments(raw: str) -> Dict[str, Dict[str, Any]]:
    """Parse an assignment response into ``error_id -> {category_id, confidence}``."""
    data = _extract_json(raw) or {}
    assignments = data.get("assignments")
    if not isinstance(assignments, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for a in assignments:
        if not isinstance(a, dict):
            continue
        error_id = str(a.get("error_id", ""))
        category_id = _slug(str(a.get("category_id", "") or "other"))
        if not error_id:
            continue
        out[error_id] = {
            "category_id": category_id or "other",
            "confidence": _clamp01(a.get("confidence", 0.5)),
        }
    return out


def parse_cluster_label(raw: str) -> Dict[str, Any]:
    """Parse a cluster-labeling response."""
    data = _extract_json(raw) or {}
    outliers = data.get("outliers")
    return {
        "id": _slug(str(data.get("id", "") or "")),
        "name": str(data.get("name", "") or ""),
        "criterion": str(data.get("criterion", "") or ""),
        "coherent": _to_bool(data.get("coherent", True), default=True),
        "outliers": [str(o) for o in outliers] if isinstance(outliers, list) else [],
    }


def parse_mappings(raw: str) -> Dict[str, Dict[str, Any]]:
    """Parse a baseline-mapping response into ``error_id -> mapping``."""
    data = _extract_json(raw) or {}
    mappings = data.get("mappings")
    if not isinstance(mappings, list):
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for m in mappings:
        if not isinstance(m, dict):
            continue
        error_id = str(m.get("error_id", ""))
        if not error_id:
            continue
        module_id = str(m.get("module_id", "") or "none").strip()
        fit = str(m.get("fit", "") or "").lower().strip()
        if fit not in ("exact", "partial", "none"):
            fit = "none" if module_id == "none" else "partial"
        if module_id == "none":
            fit = "none"
        also = m.get("also_fits")
        out[error_id] = {
            "module_id": module_id,
            "fit": fit,
            "also_fits": [str(x) for x in also] if isinstance(also, list) else [],
            "rationale": str(m.get("rationale", "") or ""),
            "confidence": _clamp01(m.get("confidence", 0.5)),
        }
    return out


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def render_items(records: Iterable[Any], *, max_chars: int = 400) -> List[Dict[str, str]]:
    """Render ``ErrorRecord``s as the ``{id, text, location}`` dicts prompts expect."""
    items: List[Dict[str, str]] = []
    for r in records:
        text = r.text.replace("\n", " ").strip()
        if len(text) > max_chars:
            text = text[: max_chars - 3] + "..."
        items.append({"id": r.error_id, "text": text, "location": r.location})
    return items


def _slug(value: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _to_bool(value: Any, *, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "yes", "1"):
            return True
        if v in ("false", "no", "0"):
            return False
    return default


def _clamp01(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.5


def dumps(obj: Any) -> str:
    """Compact JSON, used by the mock provider and for debugging."""
    return json.dumps(obj, ensure_ascii=False)
