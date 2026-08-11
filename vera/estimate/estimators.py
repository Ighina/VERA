"""
Two estimators over the candidate universe, and what each is worth.

**Capture--recapture** (OPENAI_NEW_METRICS_PLAN §9).  Treats human reviewers and
blind LLMs as two capture occasions and estimates the unseen population from
their overlap.  Implemented because it was asked for, and reported with the
diagnostic that decides whether it means anything: the ratio of observed
overlap to the overlap independence predicts.  On negatively dependent channels
--- ones that find different *kinds* of thing rather than sampling a common pool
--- this estimator explodes, and the diagnostic is what shows that rather than
letting an absurd population estimate look like a result.

**Bayesian latent class** (§4).  Treats each candidate as a noisy measurement of
an unobserved "is this really an error".  Two corrections to the plan as
written:

1. *Zero truncation.*  A candidate exists only because somebody flagged it, so
   the all-zero vote pattern is structurally unobservable.  Fitting a standard
   LCA to discovered candidates estimates prevalence on a truncated sample and
   silently biases every recall derived from it.  The likelihood here is
   divided by ``1 - P(no votes | Z)``, which is what makes the parameters mean
   what the plan wants them to mean.

2. *Reviewers are exchangeable, LLMs are not.*  Reviewer identities are
   paper-specific, so all reviewers share one detection rate (a binomial
   k-of-n vote), while each LLM is identifiable across papers and gets its own.
   Six named annotators would be six parameters the data cannot separate.

Both are reported under an explicit dependence sensitivity: the LLM arm is fit
once as three conditionally independent annotators and once collapsed to a
single annotator (perfect dependence).  The truth is between them, and the
width of that bracket is the honest uncertainty about the assumption --- far
more informative than a credible interval computed under an assumption nobody
believes.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vera.estimate.candidates import Candidate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Capture--recapture
# ---------------------------------------------------------------------------


def capture_recapture(candidates: Sequence[Candidate]) -> Dict[str, Any]:
    """Chapman-corrected two-source estimate, with a dependence diagnostic."""
    n_h = sum(1 for c in candidates if c.k_reviewers > 0)
    n_l = sum(1 for c in candidates if c.k_llm > 0)
    m = sum(1 for c in candidates if c.k_reviewers > 0 and c.k_llm > 0)
    observed = sum(1 for c in candidates if c.k_reviewers > 0 or c.k_llm > 0)

    if not n_h or not n_l:
        return {"error": "one of the two channels is empty"}

    # Chapman is the bias-corrected form and, unlike Lincoln-Petersen, is
    # defined when the overlap is zero.
    n_hat = (n_h + 1) * (n_l + 1) / (m + 1) - 1
    var = (
        (n_h + 1) * (n_l + 1) * (n_h - m) * (n_l - m)
        / ((m + 1) ** 2 * (m + 2))
    )
    se = math.sqrt(var) if var > 0 else float("nan")

    # If the two channels were independent, the overlap would be
    # n_h * n_l / N.  Comparing the observed overlap with what independence
    # predicts *at the observed union* is the cheapest available check.
    expected_if_independent = n_h * n_l / observed if observed else float("nan")
    ratio = m / expected_if_independent if expected_if_independent else float("nan")

    return {
        "n_human": n_h,
        "n_llm": n_l,
        "n_overlap": m,
        "n_observed_union": observed,
        "N_hat_chapman": round(n_hat, 1),
        "N_hat_se": round(se, 1) if se == se else None,
        "N_hat_ci95": (
            [round(max(observed, n_hat - 1.96 * se), 1), round(n_hat + 1.96 * se, 1)]
            if se == se else None
        ),
        "human_coverage_hat": round(n_h / n_hat, 4) if n_hat > 0 else None,
        "llm_coverage_hat": round(n_l / n_hat, 4) if n_hat > 0 else None,
        "dependence_diagnostic": {
            "observed_overlap": m,
            "expected_overlap_if_independent_at_union": round(expected_if_independent, 1),
            "ratio_observed_to_expected": round(ratio, 4) if ratio == ratio else None,
            "verdict": _dependence_verdict(ratio),
        },
    }


def _dependence_verdict(ratio: float) -> str:
    if ratio != ratio:
        return "not computable"
    if ratio < 0.5:
        return (
            "STRONG NEGATIVE DEPENDENCE — the channels find different kinds of "
            "error rather than sampling a common pool. The population estimate "
            "is not interpretable and must not be quoted."
        )
    if ratio < 0.8:
        return "negative dependence; the population estimate is inflated"
    if ratio > 1.5:
        return "positive dependence; the population estimate is deflated"
    return "no gross violation detected (necessary, not sufficient)"


# ---------------------------------------------------------------------------
# Bayesian latent class model
# ---------------------------------------------------------------------------


@dataclass
class LCAPrior:
    """Beta priors. Defaults are weakly informative and deliberately vague."""

    se_human: Tuple[float, float] = (1.0, 1.0)
    sp_human: Tuple[float, float] = (1.0, 1.0)
    se_llm: Tuple[float, float] = (1.0, 1.0)
    sp_llm: Tuple[float, float] = (1.0, 1.0)
    prevalence: Tuple[float, float] = (1.0, 1.0)


def fit_lca(
    candidates: Sequence[Candidate],
    *,
    draws: int = 4000,
    burn_in: int = 1000,
    thin: int = 2,
    seed: int = 0,
    prior: Optional[LCAPrior] = None,
    collapse_llms: bool = False,
    truncate: bool = True,
) -> Dict[str, Any]:
    """Gibbs sampler for the zero-truncated latent-class model.

    Parameters
    ----------
    collapse_llms:
        Treat the LLM arm as a single annotator that fired if any model did —
        the perfect-dependence end of the sensitivity bracket.
    truncate:
        Divide the likelihood by ``1 - P(no votes | Z)``. Turning this off
        reproduces the naive model, and the difference between the two is
        reported so the size of the correction is visible.
    """
    import numpy as np

    prior = prior or LCAPrior()
    rng = np.random.default_rng(seed)

    n_rev = np.array([c.n_reviewers for c in candidates], dtype=float)
    k_rev = np.array([c.k_reviewers for c in candidates], dtype=float)
    models = sorted({m for c in candidates for m in c.llm_votes})
    if collapse_llms:
        votes = np.array([[1 if c.k_llm > 0 else 0] for c in candidates], dtype=float)
        model_names = ["llm_any"]
    else:
        votes = np.array(
            [[c.llm_votes.get(m, 0) for m in models] for c in candidates], dtype=float
        )
        model_names = list(models)
    n, n_models = votes.shape
    if n == 0:
        return {"error": "no candidates"}

    # Reviewers with no denominator carry no information about Se_H.
    has_reviewers = n_rev > 0

    se_h, sp_h = 0.5, 0.9
    se_l = np.full(n_models, 0.5)
    sp_l = np.full(n_models, 0.9)
    pi = 0.5

    keep: Dict[str, List[float]] = {
        "prevalence": [], "se_human": [], "sp_human": [],
        **{f"se_{m}": [] for m in model_names},
        **{f"sp_{m}": [] for m in model_names},
        "team_recall_human": [], "n_true_errors": [],
    }

    def log_binom_term(p_h: float, p_l: np.ndarray) -> np.ndarray:
        """Log P(votes | class), up to the k-of-n binomial coefficient."""
        out = np.zeros(n)
        out += np.where(has_reviewers,
                        k_rev * math.log(max(p_h, 1e-12))
                        + (n_rev - k_rev) * math.log(max(1 - p_h, 1e-12)), 0.0)
        out += votes @ np.log(np.clip(p_l, 1e-12, 1))
        out += (1 - votes) @ np.log(np.clip(1 - p_l, 1e-12, 1))
        return out

    def log_p_silent(p_h: float, p_l: np.ndarray) -> np.ndarray:
        """Log P(no annotator flagged it | class) — the truncation term."""
        out = np.where(has_reviewers, n_rev * math.log(max(1 - p_h, 1e-12)), 0.0)
        out += float(np.sum(np.log(np.clip(1 - p_l, 1e-12, 1))))
        return out

    for it in range(draws + burn_in):
        # --- Z | votes, params (with the zero-truncation correction) --------
        log1 = math.log(max(pi, 1e-12)) + log_binom_term(se_h, se_l)
        log0 = math.log(max(1 - pi, 1e-12)) + log_binom_term(1 - sp_h, 1 - sp_l)
        if truncate:
            log1 -= np.log1p(-np.exp(np.clip(log_p_silent(se_h, se_l), -700, -1e-12)))
            log0 -= np.log1p(-np.exp(np.clip(log_p_silent(1 - sp_h, 1 - sp_l), -700, -1e-12)))
        p1 = 1.0 / (1.0 + np.exp(np.clip(log0 - log1, -700, 700)))
        z = (rng.random(n) < p1).astype(float)

        n1, n0 = float(z.sum()), float((1 - z).sum())

        # --- parameters | Z -------------------------------------------------
        a, b = prior.prevalence
        pi = float(rng.beta(a + n1, b + n0))

        a, b = prior.se_human
        hits = float((k_rev * z)[has_reviewers].sum())
        miss = float(((n_rev - k_rev) * z)[has_reviewers].sum())
        se_h = float(rng.beta(a + hits, b + miss))

        a, b = prior.sp_human
        fp = float((k_rev * (1 - z))[has_reviewers].sum())
        tn = float(((n_rev - k_rev) * (1 - z))[has_reviewers].sum())
        sp_h = float(rng.beta(a + tn, b + fp))

        a, b = prior.se_llm
        hits_l = votes.T @ z
        miss_l = (1 - votes).T @ z
        se_l = rng.beta(a + hits_l, b + miss_l)

        a, b = prior.sp_llm
        fp_l = votes.T @ (1 - z)
        tn_l = (1 - votes).T @ (1 - z)
        sp_l = rng.beta(a + tn_l, b + fp_l)

        if it >= burn_in and (it - burn_in) % thin == 0:
            keep["prevalence"].append(pi)
            keep["se_human"].append(se_h)
            keep["sp_human"].append(sp_h)
            for j, name in enumerate(model_names):
                keep[f"se_{name}"].append(float(se_l[j]))
                keep[f"sp_{name}"].append(float(sp_l[j]))
            mean_rev = float(np.mean(n_rev[has_reviewers])) if has_reviewers.any() else 0.0
            keep["team_recall_human"].append(1 - (1 - se_h) ** mean_rev)
            keep["n_true_errors"].append(n1)

    summary = {name: _summarise(values) for name, values in keep.items()}

    # Degeneracy check.  With two nearly disjoint channels the sampler can
    # settle on a solution where the latent "is an error" class is simply
    # "was found by the LLMs" — the model then relabels a channel instead of
    # recovering a latent truth, and its reviewer parameters are meaningless.
    # Detect it by asking what the fitted parameters imply for the two
    # single-channel patterns.
    human_only = np.array([1.0 if (c.k_reviewers > 0 and c.k_llm == 0) else 0.0
                           for c in candidates])
    llm_only = np.array([1.0 if (c.k_llm > 0 and c.k_reviewers == 0) else 0.0
                         for c in candidates])
    p_error = p1  # posterior P(Z=1) from the final sweep
    p_given_human = float((p_error * human_only).sum() / max(human_only.sum(), 1))
    p_given_llm = float((p_error * llm_only).sum() / max(llm_only.sum(), 1))
    separation = abs(p_given_human - p_given_llm)
    # A second failure mode the channel test cannot see: the class collapsing
    # onto ONE annotator (its sensitivity ~1 while the others sit near zero).
    # The latent variable is then that annotator's opinion wearing a hat.
    se_all = [summary[f"se_{m}"]["mean"] for m in model_names] + [summary["se_human"]["mean"]]
    top = max(se_all)
    rest = sorted(se_all)[:-1]
    single_rater = bool(top > 0.95 and (not rest or max(rest) < 0.35))
    dominant = ([*model_names, "human"][se_all.index(top)]) if single_rater else ""

    notes = []
    if separation > 0.8:
        notes.append(
            "The latent class has collapsed onto one discovery channel: the "
            "model is relabelling 'found by that channel', not recovering a "
            "latent truth."
        )
    if single_rater:
        notes.append(
            f"The latent class has collapsed onto a single annotator "
            f"('{dominant}', sensitivity {top:.3f} while every other annotator "
            f"is below 0.35): the fitted 'truth' is that annotator's opinion."
        )
    summary["degeneracy"] = {
        "p_error_given_human_only": round(p_given_human, 4),
        "p_error_given_llm_only": round(p_given_llm, 4),
        "channel_separation": round(separation, 4),
        "max_sensitivity": round(top, 4),
        "dominant_annotator": dominant,
        "single_rater_collapse": single_rater,
        "degenerate": bool(separation > 0.8 or single_rater),
        "note": " ".join(notes) or "No collapse detected.",
    }

    summary["_meta"] = {
        "n_candidates": n,
        "n_llm_annotators": n_models,
        "llm_annotators": model_names,
        "collapse_llms": collapse_llms,
        "zero_truncated": truncate,
        "draws_kept": len(keep["prevalence"]),
        "mean_reviewers_per_candidate": round(
            float(np.mean(n_rev[has_reviewers])) if has_reviewers.any() else 0.0, 3
        ),
    }
    return summary


def _summarise(values: Sequence[float]) -> Dict[str, Any]:
    import numpy as np

    if not len(values):
        return {}
    arr = np.asarray(values, dtype=float)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
        "q025": round(float(np.quantile(arr, 0.025)), 4),
        "median": round(float(np.quantile(arr, 0.5)), 4),
        "q975": round(float(np.quantile(arr, 0.975)), 4),
    }


def dependence_bracket(
    candidates: Sequence[Candidate], **kwargs: Any
) -> Dict[str, Any]:
    """Fit the model at both ends of the LLM-dependence assumption."""
    independent = fit_lca(candidates, collapse_llms=False, **kwargs)
    collapsed = fit_lca(candidates, collapse_llms=True, **kwargs)
    naive = fit_lca(candidates, collapse_llms=False, truncate=False, **kwargs)

    def band(key: str) -> Dict[str, Any]:
        lo = min(independent.get(key, {}).get("mean", float("nan")),
                 collapsed.get(key, {}).get("mean", float("nan")))
        hi = max(independent.get(key, {}).get("mean", float("nan")),
                 collapsed.get(key, {}).get("mean", float("nan")))
        return {"low": lo, "high": hi}

    return {
        "llms_independent": independent,
        "llms_collapsed": collapsed,
        "no_truncation_correction": naive,
        "assumption_bracket": {
            key: band(key)
            for key in ("prevalence", "se_human", "sp_human", "team_recall_human")
        },
    }
