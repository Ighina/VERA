# Does the human/LLM discrepancy come from reading different PDF revisions?

**Short answer: partly, but nowhere near enough. Best estimate is low single-digit
percentage points of a 20× gap.**

## The hypothesis

On the held-out test set, the human reviewers and the three blind LLM reviewers
overlap on **45 of 3,868** candidate errors — 1,135 human-only, 2,688 LLM-only.
Under independence the observed union implies ~834 overlapping detections.

A natural explanation: **they read different documents.**

- Reviewers reviewed the revision that existed at review time.
- `vera/data/openreview_loader.py` downloads `https://openreview.net/pdf?id=<forum>`,
  which returns whichever revision is **current today** — for an ICLR submission
  that is typically post-rebuttal.
- Confirmed in the data: every `wild` record carries no `paper_version` tag
  (`VeraUnversionedShare = 100.0%`), i.e. all of them were produced before
  version resolution existed.

If authors repaired the errors reviewers reported, those errors would be
**present in the human channel and absent from the paper the LLMs read**, which
would deplete the overlap exactly as observed.

## What the three tests show

Run from the repository root. Each is self-contained; the code is in
[§ The three tests](#the-three-tests).

### Test 1 — is it a reachability problem instead?

A text-only LLM cannot settle a claim that needs the code or the literature. If
that were the cause, the overlap would be concentrated in `internal` errors.

| evidence needed | human errors | also found by LLM | rate |
|---|---:|---:|---:|
| internal (paper text alone) | 720 | 28 | **0.039** |
| external (literature) | 214 | 13 | 0.061 |
| computational (run the code) | 242 | 4 | 0.017 |
| **total** | **1,180** | **45** | **0.038** |

**Flat.** Even on the 720 errors fully within reach of a text-only reader, the
overlap is 3.9%. Reachability is *not* the explanation — which leaves the
version hypothesis live, and motivates tests 2 and 3.

### Test 2 — do reviewer-cited locations still exist in today's PDF?

If the paper changed, reviewer references to "Table 3", "Section 4.2" etc.
should fail to resolve against the current text more often than the LLMs' own
references do.

| channel | located references | resolve in current PDF | rate |
|---|---:|---:|---:|
| reviewers | 1,150 | 855 | **0.743** |
| blind LLMs | 2,940 | 1,837 | 0.625 |

The blind-LLM row is the **noise floor**: those models read that exact text, so
their 62.5% is pure location-extraction noise. Reviewers score *higher*. **No
signal of reviewers pointing at structure that has since vanished.**

Caveat: the two channels' `location` strings come from different extraction
processes (one LLM reading a review, another reading a paper), so this is not a
clean like-for-like comparison — it bounds the effect rather than measuring it.

### Test 3 — were the numbers reviewers complained about corrected?

The sharpest probe, because revisions rarely delete a table; they fix wrong
values. So: do the decimals cited in each channel still appear in today's PDF?

| channel | decimals cited | still present | rate |
|---|---:|---:|---:|
| reviewers | 461 | 409 | **0.887** |
| blind LLMs | 3,432 | 3,124 | 0.910 (ceiling) |

**A 2.6-point gap against the ceiling.** Had authors corrected the numbers under
complaint, reviewer-cited decimals would be missing at a far higher rate.

## The sufficiency argument

Even granting a version effect, the arithmetic does not work:

1. It can only explain the **human-only** bucket (1,135). It says nothing about
   the **2,688 LLM-only** findings, which concern text present in the version
   the models read.
2. To close a 20× overlap deficit, roughly **93% of reviewer-reported errors
   would have to have been fixed** between review and scrape — in papers that
   were nonetheless *rejected*. Papers whose authors repaired 93% of reported
   errors mostly do not get rejected.

## Conclusion

Version mismatch is **real but small**, on the order of a few percentage points.
The remaining gap is better explained by:

- **matcher under-merging** — the LLM judge already recovered 1.7× more matches
  than cosine at 0.72 (0.066 vs 0.039), and the threshold is still uncalibrated;
- **genuine divergence** — the LLM arm produces 2.9× more findings per paper
  (13.3 vs 4.6), 47% of them minor and 89% internal, against reviewers' 24%
  minor and 61% internal. The channels are not looking at the same granularity.

This does **not** mean the version work was unnecessary. Verifying a
post-rebuttal PDF against pre-rebuttal reviews is still the wrong comparison and
should be fixed for the final numbers; it simply is not what produced the
near-disjointness.

---

## The three tests

Save each block and run it from the repository root. They read only local files
— no API access, no cost.

Requires: `data/VERA/error.jsonl`, `data/VERA/zeroshot_error.jsonl`,
`output/wild/candidates.jsonl` (`python run.py candidates --split-role test`),
`output/benchmark/split.json` (`python run.py split`), and the scrape cache in
`data/openreview_cache/`.

### `test1_reachability.py`

```python
"""Test 1 — is the overlap deficit explained by what the LLM can reach?"""
import json, collections

recs = {}
for f in ("data/VERA/error.jsonl", "data/VERA/zeroshot_error.jsonl"):
    for line in open(f, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            recs[r["error_id"]] = r

cands = [json.loads(l) for l in open("output/wild/candidates.jsonl", encoding="utf-8") if l.strip()]

tot, hit = collections.Counter(), collections.Counter()
for c in cands:
    if c["k_reviewers"] == 0:
        continue
    verifiability = None
    for mid in c["member_ids"]:
        r = recs.get(mid)
        if r and r["condition"] == "mine":
            verifiability = r.get("verifiability") or "unstated"
            break
    if verifiability is None:
        continue
    tot[verifiability] += 1
    if c["k_llm"] > 0:
        hit[verifiability] += 1

print("Overlap rate of HUMAN-reported errors, by the evidence they need:\n")
print(f"{'evidence needed':16}{'human errors':>14}{'also found by LLM':>19}{'rate':>8}")
for v in ("internal", "external", "computational", "unstated"):
    if tot[v]:
        print(f"{v:16}{tot[v]:>14}{hit[v]:>19}{hit[v]/tot[v]:>8.3f}")
n, k = sum(tot.values()), sum(hit.values())
print(f"{'TOTAL':16}{n:>14}{k:>19}{k/n:>8.3f}")
print(f"\nReachable in principle (internal only): {tot['internal']}/{n} = {tot['internal']/n:.1%}")
print(f"Overlap within that reachable subset:   {hit['internal']}/{tot['internal']} = "
      f"{hit['internal']/tot['internal']:.3f}")
```

### `test2_locations.py`

```python
"""Test 2 — do reviewer-cited locations still exist in today's PDF?"""
import json, re, collections, pathlib

texts = {}
for p in pathlib.Path("data/openreview_cache").glob("*.json"):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if d and d.get("paper_id"):
        texts[d["paper_id"]] = (d.get("full_text") or "").lower()

test = set(json.load(open("output/benchmark/split.json"))["test"])
REF = re.compile(r"\b(table|figure|fig|section|sec|equation|eq|appendix)\s*\.?\s*([0-9]{1,2})\b", re.I)
ALTS = {"fig": ["figure", "fig"], "figure": ["figure", "fig"],
        "sec": ["section", "sec"], "section": ["section", "sec"],
        "eq": ["equation", "eq"], "equation": ["equation", "eq"],
        "table": ["table"], "appendix": ["appendix"]}

stats = collections.defaultdict(lambda: [0, 0])
for f, cond in (("data/VERA/error.jsonl", "mine"), ("data/VERA/zeroshot_error.jsonl", "wild")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["condition"] != cond or r["paper_id"] not in test or not r.get("is_error"):
            continue
        text = texts.get(r["paper_id"])
        if not text:
            continue
        m = REF.search(r.get("location") or "")
        if not m:
            continue
        kind, num = m.group(1).lower(), m.group(2)
        ok = any(re.search(rf"\b{a}\s*\.?\s*{num}\b", text) for a in ALTS[kind])
        stats[cond][0] += 1
        stats[cond][1] += int(ok)

print(f"{'channel':12}{'located refs':>14}{'resolve in current PDF':>25}{'rate':>8}")
for cond, label in (("mine", "reviewers"), ("wild", "blind LLMs")):
    n, ok = stats[cond]
    if n:
        print(f"{label:12}{n:>14}{ok:>25}{ok/n:>8.3f}")
print("\nThe blind-LLM row is the NOISE FLOOR: those models read that exact text,")
print("so anything below 1.0 there is location-extraction noise, not revision.")
```

### `test3_numbers.py`

```python
"""Test 3 — were the numbers reviewers complained about silently corrected?"""
import json, re, pathlib, collections

texts = {}
for p in pathlib.Path("data/openreview_cache").glob("*.json"):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        continue
    if d and d.get("paper_id"):
        texts[d["paper_id"]] = d.get("full_text") or ""

test = set(json.load(open("output/benchmark/split.json"))["test"])
NUM = re.compile(r"(?<![\w.])\d+\.\d+(?![\w])")   # decimals: what revisions correct

stats = collections.defaultdict(lambda: [0, 0])
for f, cond in (("data/VERA/error.jsonl", "mine"), ("data/VERA/zeroshot_error.jsonl", "wild")):
    for line in open(f, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r["condition"] != cond or r["paper_id"] not in test or not r.get("is_error"):
            continue
        text = texts.get(r["paper_id"])
        if not text:
            continue
        nums = {n for n in NUM.findall(r.get("claim", "") + " " + r.get("description", ""))
                if len(n) >= 3}
        for n in sorted(nums)[:4]:        # sorted => reproducible; cap so one
                                          # verbose finding cannot dominate
            stats[cond][0] += 1
            stats[cond][1] += int(n in text)

print(f"{'channel':12}{'decimals cited':>16}{'present in current PDF':>25}{'rate':>8}")
for cond, label in (("mine", "reviewers"), ("wild", "blind LLMs")):
    n, ok = stats[cond]
    if n:
        print(f"{label:12}{n:>16}{ok:>25}{ok/n:>8.3f}")
print("\nIf revisions had corrected the numbers reviewers complained about,")
print("reviewer-cited decimals would be MISSING from today's PDF at an elevated rate.")
print("The blind-LLM row is the ceiling — those models quoted that very text.")
```

---

## Settling it properly (needs OpenReview credentials)

The three tests above bound the effect from local data. The decisive experiment
re-runs the blind arm on the **revision the reviewers actually read** and
measures whether the overlap moves.

```bash
export OPENREVIEW_USERNAME=...   # a free openreview.net account
export OPENREVIEW_PASSWORD=...

# 1. FREE, no LLM calls. Resolve which revision each paper was reviewed at.
#    If revised_during_review_rate is ~0, the hypothesis is dead here.
python run.py versions --dataset openreview --paper-version earliest_review

# 2. Re-run the blind arm against that revision (this costs LLM calls).
python run.py verify --condition wild --paper-version earliest_review \
    --dataset openreview --provider claude --provider openai --provider deepseek

# 3. Rebuild the candidate universe and compare the overlap.
python run.py candidates --split-role test
python run.py estimate
```

**Start with step 1 — it is free.** `output/wild/paper_versions.json` reports
`n_revised_during_review` (a PDF revision landed strictly between the first and
last review of a paper) and how many papers resolved to a specific revision.
Read `revised_during_review_rate` first:

| what you see | what it means |
|---|---|
| rate ≈ 0 | papers were not revised during review; hypothesis dead, stop here |
| rate moderate, resolution high | worth paying for step 2 |
| most papers unresolved | the API could not address the revisions; treat the local bounds above as the answer |

**What to look for in step 3.** The number to watch is `n_overlap` in
`output/wild/estimates.json` and the `both` bucket in `candidates_summary.json`,
currently **45**. The version hypothesis predicts a substantial rise. Based on
tests 2 and 3 I expect a small one — a few points at most.

### A trap that used to make this test silently do nothing

Until this was fixed, `verify --condition wild` keyed its resume ledger on
`(paper_id, "wild", "paper", model)` with no version in it. Re-running at a
different `--paper-version` was therefore **skipped wholesale as already done**,
and any records it did write would have been indistinguishable from the first
run. The revision is now part of the work-unit identity and of the record's
`variant` field. Unversioned runs still key on `"paper"`, so existing ledgers
resume unaffected.

If you re-run and see `Resuming: N work unit(s) already done` followed by zero
new findings, that is the bug returning — check that `--paper-version` is set to
something other than `current`.
