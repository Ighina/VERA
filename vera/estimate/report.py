"""Rendering the reference-validity estimates."""

from __future__ import annotations

from typing import Any, Dict, Optional


def _band(entry: Optional[Dict[str, Any]]) -> str:
    if not entry:
        return "—"
    return f"{entry['mean']:.3f} [{entry['q025']:.3f}, {entry['q975']:.3f}]"


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# How complete and how accurate is the reviewer reference?",
        "",
        f"- Candidate universe: **{report['n_candidates']}** candidates over "
        f"{report['n_papers']} papers (human reviewers ∪ blind LLM reviewers)",
        f"- Matcher: `{report['matcher']}`"
        + (f" @ {report['match_threshold']}" if report.get("match_threshold") else ""),
        "",
        "> Every quantity below is conditional on the matcher: a *candidate* "
        "exists because the matcher merged some findings and not others. Under-"
        "merging inflates the candidate count and depresses the overlap between "
        "channels, which biases both estimators. Re-run at a calibrated "
        "threshold before quoting anything here.",
        "",
        "## Disagreement patterns",
        "",
        "`H<k>/L<k>` = flagged by k reviewers and k blind LLMs. These are the "
        "strata an adjudication sample should be drawn from.",
        "",
        "| pattern | candidates |",
        "| --- | ---: |",
    ]
    for pattern, count in report["patterns"].items():
        lines.append(f"| `{pattern}` | {count} |")

    cr = report.get("capture_recapture") or {}
    diag = cr.get("dependence_diagnostic") or {}
    lines += [
        "",
        "## Capture–recapture",
        "",
        f"- human channel: {cr.get('n_human')} · LLM channel: {cr.get('n_llm')} "
        f"· overlap: **{cr.get('n_overlap')}** · union: {cr.get('n_observed_union')}",
        f"- Chapman estimate of the total population: **{cr.get('N_hat_chapman')}** "
        f"(95% CI {cr.get('N_hat_ci95')})",
        f"- implied human coverage: **{cr.get('human_coverage_hat')}**, "
        f"LLM coverage: {cr.get('llm_coverage_hat')}",
        "",
        "**Independence diagnostic.** Observed overlap "
        f"{diag.get('observed_overlap')} against "
        f"{diag.get('expected_overlap_if_independent_at_union')} expected if the "
        f"channels were independent — ratio "
        f"**{diag.get('ratio_observed_to_expected')}**.",
        "",
        f"> {diag.get('verdict', '')}",
        "",
    ]

    lca = report.get("latent_class")
    if lca:
        lines += [
            "## Bayesian latent-class model",
            "",
            "Reviewers share one detection rate (their identities are "
            "paper-specific, so they are exchangeable); each LLM is identifiable "
            "across papers and gets its own. The likelihood is **zero-truncated**: "
            "a candidate exists only because somebody flagged it, so the all-zero "
            "pattern is unobservable and must be conditioned out.",
            "",
            "| quantity | LLMs independent | LLMs collapsed (perfect dependence) | no truncation (wrong, for comparison) |",
            "| --- | --- | --- | --- |",
        ]
        rows = [
            ("prevalence", "P(candidate is a real error)"),
            ("se_human", "reviewer sensitivity (per reviewer)"),
            ("sp_human", "reviewer specificity"),
            ("team_recall_human", "team recall — any of ~3 reviewers"),
        ]
        for key, label in rows:
            lines.append(
                f"| {label} | {_band(lca['llms_independent'].get(key))} "
                f"| {_band(lca['llms_collapsed'].get(key))} "
                f"| {_band(lca['no_truncation_correction'].get(key))} |"
            )

        independent = lca["llms_independent"]
        llm_rows = [k for k in independent if k.startswith("se_") and k != "se_human"]
        if llm_rows:
            lines += ["", "| blind LLM | sensitivity | specificity |", "| --- | --- | --- |"]
            for key in sorted(llm_rows):
                name = key[3:]
                lines.append(
                    f"| `{name}` | {_band(independent.get(key))} "
                    f"| {_band(independent.get('sp_' + name))} |"
                )

        for variant in ("llms_independent", "llms_collapsed"):
            deg = (lca.get(variant) or {}).get("degeneracy") or {}
            if deg.get("degenerate"):
                lines += [
                    "",
                    f"> **The `{variant}` fit is degenerate.** "
                    f"P(error | human-only candidate) = "
                    f"{deg['p_error_given_human_only']}, "
                    f"P(error | LLM-only candidate) = "
                    f"{deg['p_error_given_llm_only']}. {deg['note']}",
                ]

        bracket = lca.get("assumption_bracket", {})
        recall = bracket.get("team_recall_human", {})
        lines += [
            "",
            f"**The dependence bracket is the honest interval.** Team human "
            f"recall lies in [{recall.get('low', float('nan')):.3f}, "
            f"{recall.get('high', float('nan')):.3f}] depending on whether the "
            f"three blind LLMs are treated as independent annotators or as one. "
            f"Neither end is believable on its own; the width is what the "
            f"conditional-independence assumption is worth here.",
            "",
            "> Report as *\"estimated under a latent-class model with "
            "conditional-independence assumptions\"* — never as an established "
            "reviewer recall.",
            "",
        ]

    lines += [
        "## What none of this can do",
        "",
        "No procedure built on these annotators can see an error that every "
        "reviewer and every model missed. The blind LLM arm adds a second "
        "discovery channel, which shrinks that blind spot; it does not remove "
        "it. Population-level claims stay conditional on the union being a fair "
        "sample of the error space, which is exactly what the independence "
        "diagnostic tests and, on negatively dependent channels, rejects.",
        "",
    ]
    return "\n".join(lines)
