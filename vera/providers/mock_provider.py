"""
Mock provider for offline testing of the full pipeline.

Produces deterministic pseudo-responses derived from a hash of the prompt and
the "model" name, so runs are reproducible and different mock models
(``mock:a``, ``mock:b``) disagree with each other in a controlled way — useful
for exercising aggregation, agreement, alignment and clustering without any
API key.

Dispatch is on the ``[VERA-TASK: <name>]`` marker that every "in the wild"
system prompt carries (see :mod:`vera.wild.prompts`); the legacy taxonomy
prompts have no marker and fall through to the per-module annotation branch.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, List, Tuple

from vera.providers.base import BaseProvider, ProviderConfig

# Canned error phrasings, used so that mock findings look like findings and
# cluster into something with visible structure.
_MOCK_KINDS = [
    ("number mismatch with table", "The reported gain does not match the table it cites."),
    ("test set leakage", "Preprocessing statistics are computed before the split."),
    ("unsupported generalisation claim", "A general conclusion is drawn from one dataset."),
    ("broken derivation step", "An equation does not follow from the previous one."),
    ("citation does not support claim", "A cited work does not contain the claimed result."),
    ("missing variance reporting", "A comparison is made without error bars or seeds."),
    ("internal contradiction", "Two sections state incompatible things about the setup."),
    ("unfair baseline tuning", "The baseline is run at default settings while ours is tuned."),
]

_MOCK_OBJECTIONS = [
    ("novelty", "The contribution is close to existing work."),
    ("clarity", "Section 3 is hard to follow."),
    ("significance", "The improvement is unlikely to matter in practice."),
    ("missing_experiment", "Another dataset would strengthen the claims."),
]


def _hash01(*parts: str) -> float:
    """Deterministic hash of strings to a float in [0, 1)."""
    digest = hashlib.sha256("||".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def _task_of(system_prompt: str) -> str:
    match = re.search(r"\[VERA-TASK:\s*([a-z_]+)\]", system_prompt)
    return match.group(1) if match else ""


def _ids_of(user_prompt: str) -> List[str]:
    return re.findall(r"^- \[([^\]]+)\]", user_prompt, flags=re.MULTILINE)


class MockProvider(BaseProvider):
    """Deterministic offline annotator (no API calls)."""

    def __init__(self, config: ProviderConfig):
        super().__init__(config)
        self._model = config.model or "mock"

    @property
    def name(self) -> str:
        return f"mock/{self._model}"

    def _complete(self, system_prompt: str, user_prompt: str) -> str:
        task = _task_of(system_prompt)
        # The system prompt is part of the key: two benchmark arms differ only
        # there (same paper, different taxonomy), so keying on the user prompt
        # alone would make every arm produce identical output and the offline
        # smoke test would silently exercise nothing.
        key = hashlib.sha256(
            (user_prompt + "||" + system_prompt).encode("utf-8")
        ).hexdigest()[:16]

        if task in ("mine", "wild", "guided", "audit"):
            return self._findings(task, key, system_prompt)
        if task == "match":
            return self._match(user_prompt, key)
        if task == "induce":
            return self._induce(user_prompt, key)
        if task == "merge":
            return self._merge(user_prompt)
        if task == "assign":
            return self._assign(system_prompt, user_prompt, key)
        if task == "label_cluster":
            return self._label(user_prompt, key)
        if task == "map_baseline":
            return self._map(system_prompt, user_prompt, key)
        return self._annotations(system_prompt, key)

    # ------------------------------------------------------------------
    # "In the wild" extraction
    # ------------------------------------------------------------------

    @staticmethod
    def _modules_of(system_prompt: str) -> List[str]:
        """Module ids of a guided or audit prompt.

        The two render the taxonomy differently — a bullet list vs. the
        structured document of :mod:`vera.audit.prompts` — so both shapes are
        recognised here rather than constraining how prompts may look.
        """
        modules = re.findall(r"- \*\*([a-z_]+)\*\* \(", system_prompt)
        if modules:
            return modules
        # The audit document heads each module with "### <n>. <Name>  (`id`)".
        return re.findall(r"^#{2,4} \d+\. .*\(`([a-z0-9_]+)`\)", system_prompt, re.MULTILINE)

    def _findings(self, task: str, key: str, system_prompt: str) -> str:
        n = int(_hash01(key, self._model, "n") * 4)  # 0-3 findings
        modules = self._modules_of(system_prompt)

        findings: List[Dict[str, Any]] = []
        for i in range(n):
            r = _hash01(key, self._model, str(i))
            kind, description = _MOCK_KINDS[int(r * len(_MOCK_KINDS))]
            item: Dict[str, Any] = {
                "claim": f"{description[:-1]} (mock finding {i + 1}).",
                "description": description,
                "location": f"Section {1 + int(r * 5)}",
                "evidence": "mock verbatim quote ...",
                "error_kind": kind,
                "is_error": True,
                "objection_kind": "",
                "severity": ["fatal", "major", "minor", "cosmetic"][int(r * 4)],
                "verifiability": ["internal", "external", "computational"][int(r * 3)],
                "confidence": round(0.5 + r / 2, 3),
            }
            if task in ("guided", "audit"):
                item["module_id"] = modules[int(r * len(modules))] if modules else "none"
            findings.append(item)

        # The audit task also reports what it did with every module.
        if task == "audit":
            flagged = {f.get("module_id") for f in findings}
            coverage = [
                {
                    "module_id": module_id,
                    "verdict": (
                        "findings" if module_id in flagged
                        else "not_applicable" if _hash01(key, module_id, "na") < 0.15
                        else "clean"
                    ),
                    "note": "mock coverage note",
                }
                for module_id in modules
            ]
            return json.dumps({"findings": findings, "module_coverage": coverage})

        # Only the mining condition reports non-error objections.
        if task == "mine":
            for i in range(int(_hash01(key, self._model, "obj") * 3)):
                r = _hash01(key, self._model, "obj", str(i))
                objection_kind, description = _MOCK_OBJECTIONS[int(r * len(_MOCK_OBJECTIONS))]
                findings.append({
                    "claim": f"{description[:-1]} (mock objection {i + 1}).",
                    "description": description,
                    "location": "",
                    "evidence": "mock verbatim quote ...",
                    "error_kind": objection_kind,
                    "is_error": False,
                    "objection_kind": objection_kind,
                    "severity": "",
                    "verifiability": "",
                    "confidence": round(0.4 + r / 2, 3),
                })
        return json.dumps({"findings": findings})

    # ------------------------------------------------------------------
    # Judging tasks
    # ------------------------------------------------------------------

    @staticmethod
    def _split_sets(user_prompt: str) -> Tuple[List[str], List[str]]:
        head, _, tail = user_prompt.partition("## Set B")
        return _ids_of(head), _ids_of(tail)

    def _match(self, user_prompt: str, key: str) -> str:
        a_ids, b_ids = self._split_sets(user_prompt)
        pairs = []
        for i, (a, b) in enumerate(zip(a_ids, b_ids)):
            r = _hash01(key, self._model, a, b)
            if r < 0.35:  # a controlled amount of agreement
                pairs.append({
                    "a_id": a, "b_id": b,
                    "verdict": "same" if r < 0.25 else "related",
                    "rationale": "mock alignment",
                    "confidence": round(0.5 + r, 3),
                })
        return json.dumps({"pairs": pairs})

    def _induce(self, user_prompt: str, key: str) -> str:
        ids = _ids_of(user_prompt)
        n_categories = max(2, min(6, len(ids) // 4 or 2))
        buckets: Dict[int, List[str]] = {i: [] for i in range(n_categories)}
        for error_id in ids:
            buckets[int(_hash01(key, error_id) * n_categories)].append(error_id)
        return json.dumps({"categories": [
            {
                "id": f"mock_category_{i}",
                "name": _MOCK_KINDS[i % len(_MOCK_KINDS)][0].title(),
                "criterion": _MOCK_KINDS[i % len(_MOCK_KINDS)][1],
                "member_ids": members,
            }
            for i, members in buckets.items() if members
        ]})

    @staticmethod
    def _merge(user_prompt: str) -> str:
        ids = _ids_of(user_prompt)
        n = max(2, min(8, len(ids) // 2 or 2))
        return json.dumps({"taxonomy": [
            {
                "id": f"merged_{i}",
                "name": _MOCK_KINDS[i % len(_MOCK_KINDS)][0].title(),
                "criterion": _MOCK_KINDS[i % len(_MOCK_KINDS)][1],
                "parent": "",
                "absorbed": ids[i::n],
            }
            for i in range(n)
        ]})

    def _assign(self, system_prompt: str, user_prompt: str, key: str) -> str:
        categories = re.findall(r"- \*\*([a-z0-9_]+)\*\*", system_prompt) or ["other"]
        return json.dumps({"assignments": [
            {
                "error_id": error_id,
                "category_id": categories[int(_hash01(key, error_id) * len(categories))],
                "confidence": round(0.5 + _hash01(error_id, self._model) / 2, 3),
            }
            for error_id in _ids_of(user_prompt)
        ]})

    def _label(self, user_prompt: str, key: str) -> str:
        i = int(_hash01(key, self._model) * len(_MOCK_KINDS))
        kind, criterion = _MOCK_KINDS[i]
        return json.dumps({
            "id": re.sub(r"[^a-z0-9]+", "_", kind),
            "name": kind.title(),
            "criterion": criterion,
            "coherent": _hash01(key, "coherent") > 0.2,
            "outliers": [],
        })

    def _map(self, system_prompt: str, user_prompt: str, key: str) -> str:
        modules = re.findall(r"- \*\*([a-z_]+)\*\* \(", system_prompt) or ["none"]
        mappings = []
        for error_id in _ids_of(user_prompt):
            r = _hash01(key, error_id, self._model)
            if r < 0.2:  # a realistic share falls outside the taxonomy
                mappings.append({
                    "error_id": error_id, "module_id": "none", "fit": "none",
                    "also_fits": [], "rationale": "mock: no module fits",
                    "confidence": round(0.5 + r, 3),
                })
            else:
                mappings.append({
                    "error_id": error_id,
                    "module_id": modules[int(r * len(modules))],
                    "fit": "exact" if r > 0.6 else "partial",
                    "also_fits": [],
                    "rationale": "mock mapping",
                    "confidence": round(0.4 + r / 2, 3),
                })
        return json.dumps({"mappings": mappings})

    # ------------------------------------------------------------------
    # Legacy per-module annotation / free-form extraction
    # ------------------------------------------------------------------

    def _annotations(self, system_prompt: str, paper_key: str) -> str:
        module_ids = re.findall(r"\*\*(\w+)\*\* \(", system_prompt)

        annotations: List[Dict[str, Any]] = []
        for module_id in module_ids:
            r = _hash01(paper_key, module_id, self._model)
            if r < 0.25:
                label = "present"
            elif r < 0.35:
                label = "unverifiable"
            else:
                label = "absent"
            review_flags = _hash01(paper_key, module_id, self._model, "rev") < 0.4
            annotations.append({
                "module_id": module_id,
                "review_flags": review_flags,
                "review_evidence": "mock review evidence" if review_flags else "",
                "label": label,
                "paper_evidence": "mock paper evidence" if label == "present" else "",
                "location": "Section 1" if label == "present" else "",
                "severity": "major" if label != "absent" else "",
                "rationale": f"Deterministic mock label ({label}).",
                "confidence": round(0.5 + r / 2, 3),
            })

        # The legacy extraction path looks for "errors"; the annotation
        # path looks for "annotations".  Emit both.
        errors = [
            {
                "error_type": a["module_id"],
                "error_name": a["module_id"],
                "location": a["location"],
                "rationale": a["rationale"],
                "confidence": a["confidence"],
            }
            for a in annotations
            if a["label"] == "present"
        ]
        return json.dumps({"annotations": annotations, "errors": errors})
