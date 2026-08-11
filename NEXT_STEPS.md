# NEXT_STEPS — from here to the results table

Concrete plan for (1) finalising the dataset and gold standard, (2) fixing which
metrics get computed and which claims they license, and (3) running the four
baselines. Written after the version testing (`test_version.md`) and the
reference-validity estimation (README § *Is the reference any good?*).

---

## 0. Where things stand

| asset | state | location |
|---|---|---|
| mined reviewer errors | **done** — 811 papers, 3 models, 46,348 records (11,054 errors) | `data/VERA/error.jsonl` |
| zero-shot LLM findings | **done** — 809 papers, 3 models, 10,719 findings | `data/VERA/zeroshot_error.jsonl` |
| reviewer reference | **done** — 3,636 distinct errors over 743 papers | `output/wild/reference.jsonl` |
| train/test split | **done** — 554 / 257, 200-paper induction sample | `output/benchmark/split.json` |
| candidate universe (test) | **done** — 3,868 candidates | `output/wild/candidates.jsonl` |
| zero-shot scored | **done** — recall 0.039 (cosine\@0.72) / 0.066 (LLM judge) | `output/benchmark/scores_reference*.json` |
| matcher threshold | **NOT calibrated** — blocks everything downstream | sheet 1 |
| induced taxonomy | **NOT done** — embedding route gave k=6 at silhouette 0.047 | — |
| PaperAudit / SPOT / induced arms | **NOT run** | — |
| gold standard | **NOT built** | — |
| paper versions | **unresolved** — every record is `unversioned` | — |

---

## 1. Five findings that constrain the design

These are settled by evidence gathered so far. The plan below follows from them.

**1.1 The matcher threshold is the largest single source of uncertainty.**
Zero-shot recall moves 0.039 → 0.126 → 0.156 as the cosine cut-off goes
0.72 → 0.62 → 0.55, and the LLM judge lands at 0.066. Nothing downstream —
reference, candidates, gold de-duplication, every score — is stable until this
is calibrated against human judgement. **This blocks everything.**

**1.2 Reviewer coverage cannot be estimated.** Human and blind-LLM channels
overlap on 45 of 3,868 candidates against 834 expected under independence
(ratio 0.054). Capture–recapture returns N̂ = 70,192 (absurd); all three
latent-class fits are degenerate. **Consequence: the metric plan must not
contain any quantity that divides by an estimated reviewer coverage.** No
"corrected recall", no population-level claims.

**1.3 The models do not agree with each other either.** Within the zero-shot
arm, 3 models produced 3,419 findings that merged into 2,733 candidates — a
20% merge rate. **2,178 (80%) were found by exactly one model; only 131 (4.8%)
by all three.** So "LLM consensus" is not a meaningful object here, and the
candidate pool grows almost linearly with every arm added. This is what makes
exhaustive gold unaffordable (§3).

**1.4 Version mismatch is real but small.** Reviewer-cited decimals still
appear in today's PDF at 0.887 against a 0.910 ceiling; reviewer-cited
locations resolve at 0.743 against a 0.625 noise floor. Version mismatch
explains low single-digit percentage points, not the 20× overlap deficit. **Do
not block on re-running the arms at the reviewed revision.** Report the
diagnostic instead (§4, Phase 0).

**1.5 There is a circularity trap in the gold set.** The current
`gold_test_set.csv` is the union of reviewer errors *and zero-shot findings*.
If systems are scored against a gold set the zero-shot arm helped generate, the
zero-shot arm is credited for items it proposed itself, while arms that did not
contribute get no such benefit. **The main comparison must be scored against
reviewer-originated gold only.** (§3.2)

---

## 2. The critical ordering fix

The gold pool must be built **after** every arm has run, not before.

Gold mode treats the annotated set as exhaustive for its papers: a system
finding that matches nothing counts as a false positive. If gold is built from
reviewer + zero-shot candidates only, then a PaperAudit or induced-taxonomy arm
that finds a genuine error neither of those proposed is punished for it.

```
        WRONG                              RIGHT
  build gold  ─────┐                run all arms ─────┐
  run arms    ─────┤                build pool   ─────┤
  score            │                annotate          │
                   ▼                score             ▼
   arms' novel findings          every arm's findings are
   score as false positives      in the pool and can be judged
```

This is the single most expensive mistake available here: it would waste the
entire annotation budget and produce a table biased toward the arms that
happened to run first.

---

## 3. Establishing the final dataset and gold standard

### 3.1 Why exhaustive gold is off the table

Measured, not guessed: 10.6 distinct LLM candidates and 4.6 reviewer errors per
test paper, with only 20% cross-model merging. Projecting four arms:

| gold papers | candidates to adjudicate | hours at 2 min/item |
|---:|---:|---:|
| 125 | ~3,500 | **~117 h** |
| 80 | ~2,240 | ~75 h |
| 40 | ~1,120 | ~37 h |

Exhaustive adjudication of 125 papers across four arms is not a realistic
budget, and cutting to 40 papers would leave the F1 confidence intervals too
wide to separate the arms.

### 3.2 The two-tier gold standard (recommended)

Exhaustive annotation is only required for **recall against a complete gold**.
Precision does not need it — precision needs a *random sample of each system's
own findings*. Splitting the two collapses the budget by ~70% and removes the
circularity at the same time.

**Tier 1 — the recall target: verified reviewer errors.**
Adjudicate every reviewer-reported error on the gold papers. Nothing a system
produced enters this set, so no system has an advantage in it.

- Source: `output/wild/reference.jsonl` restricted to the gold papers.
- Volume: 4.6 × 125 ≈ **575 items** (~19 h).
- Yields: **verified reviewer-error recall** per arm — "of the reviewer-reported
  errors that a human confirmed are real, how many did the system find?"

**Tier 2 — the precision target: a sample of each arm's own findings.**
For each arm, draw a random sample of its findings on the gold papers and
adjudicate them.

- Volume: 4 arms × **120 items** = **480 items** (~16 h).
- Yields: **precision** per arm with bootstrap CIs, on the arm's natural output
  distribution. Random sampling means no weights are needed; stratifying by
  model would need them.

**Total: ~1,055 items, ~35 hours** — against 117 for the exhaustive route.

**F1** is then computed from tier-1 recall and tier-2 precision, reported with
the explicit caveat that recall is against *verified reviewer errors*, not
against all errors in the paper (which is unknowable — §1.2).

### 3.3 The sheets you already have, and what changes

| sheet | status under this plan |
|---|---|
| `matcher_calibration.csv` | **use as is.** 315 pairs, do first. |
| `pattern_adjudication.csv` | **use as is.** 229 items, decides the narrative (README § *The two paths out*). |
| `gold_test_set_subset125.csv` | **regenerate after the arms run.** Then split into tier 1 (filter `reported_by` = `reviewers`) and tier 2 (per-arm samples). |
| `cluster_evaluation.csv` | **regenerate after induction.** The current one samples the weak k=6 embedding partition; the paper's taxonomy will come from the LLM route. |

---

## 4. The plan, phase by phase

### Phase 0 — free diagnostics (do today, no cost)

```bash
export OPENREVIEW_USERNAME=...  export OPENREVIEW_PASSWORD=...
python run.py versions --dataset openreview --paper-version earliest_review
```

Produces `output/wild/paper_versions.json`. Read `revised_during_review_rate`.
This is a **reported number in the paper** (§1.4) and costs nothing. Only if it
comes back high (say > 0.4) is re-running the arms at the reviewed revision
worth reconsidering.

### Phase 1 — calibrate the matcher (blocks everything)

1. Annotate `annotation/matcher_calibration.csv` — 315 pairs, ~3 h.
2. `python tools/calibrate_matcher.py annotation/matcher_calibration.csv`
3. Record the best-F1 threshold **and** whether `related` should count as a
   match. If the F1 curve is flat across a range, take the midpoint and report
   the range as a sensitivity.

Call the chosen value `$T` below.

### Phase 2 — rebuild everything at the calibrated threshold

```bash
python run.py reference --reference-agreement majority --match-threshold $T
python run.py candidates --split-role test --match-threshold $T
python run.py estimate                       # re-report the diagnostics at $T
python run.py score --mode reference --match-threshold $T   # zero-shot, updated
```

Expect the 98.2% reference singleton rate to move. Whatever it becomes at `$T`
is the number for the paper, and the old one should not be quoted.

### Phase 3 — induce the taxonomy from the training papers only

```bash
python run.py induce  --split-role train --judge-provider claude
python run.py cluster --split-role train --algorithm kmeans --k-range 6:31
python run.py compare-clusters
```

`--split-role train` is the leakage guard — without it the taxonomy sees the
papers it will later be scored on. The LLM route is the one the paper should
lean on; the embedding route is the cross-check (currently a weak one:
silhouette 0.047).

Then regenerate and annotate the cluster sheet:

```bash
python tools/make_annotation_sheets.py --only clusters --out annotation
```

72 intruder tasks, ~2 h. Chance is 1/6 = 0.167; accuracy at chance means the
partition is not a taxonomy and the paper must say so.

### Phase 4 — run the three remaining arms (the expensive step)

```bash
python run.py benchmark --arm paperaudit --arm spot --arm induced \
    --provider claude --provider openai --provider deepseek \
    --concurrency 4
```

- **Volume:** 3 arms × 3 models × 257 test papers = **2,313 calls**, each
  carrying up to 60k characters of paper text (~15k tokens) — roughly 35M input
  tokens. Comparable to what the existing zero-shot corpus run already cost.
- `zeroshot` is **not** in the list: `score` picks it up from
  `data/VERA/zeroshot_error.jsonl` automatically.
- Resumable, and each arm is keyed separately in the ledger, so a crash costs
  only the cells in flight.

Interim result available immediately, before any annotation:

```bash
python run.py score --mode reference --match-threshold $T
python tools/compare_matchers.py
```

This gives the four-arm comparison against the reviewer reference with paired
bootstrap CIs — a complete results table, on a weak reference.

### Phase 5 — build the annotation pools (only now)

```bash
python tools/make_annotation_sheets.py --only gold --gold-papers 125 \
    --match-threshold $T --carry-over annotation/gold_test_set_subset125.csv
```

The pool now contains every arm's findings. Then split it:

- **Tier 1** — rows with `reported_by` = `reviewers` (or `reviewers+llm`), which
  is the reviewer-originated recall target.
- **Tier 2** — a random sample of ~120 findings per arm. *(Needs a small tool;
  see §6.)*

### Phase 6 — annotate

| sheet | items | hours | when |
|---|---:|---:|---|
| matcher calibration | 315 | ~3 | Phase 1, blocks all |
| pattern adjudication | 229 | ~8 | any time after Phase 2 |
| cluster evaluation | 72 tasks | ~2 | after Phase 3 |
| tier 1 — reviewer errors | ~575 | ~19 | after Phase 5 |
| tier 2 — per-arm precision | ~480 | ~16 | after Phase 5 |
| **total** | | **~48 h** | |

Annotation rules, column semantics and blinding are documented per sheet in the
README § *Manual annotation*.

### Phase 7 — final scoring

```bash
python tools/gold_from_csv.py annotation/gold_tier1.csv
python run.py score --mode gold --match-threshold $T \
    --restrict-papers output/benchmark/gold_papers.json
```

Precision comes from tier 2 (§6), F1 from the two combined.

---

## 5. The metrics specification

### 5.1 What to compute

| metric | definition | source |
|---|---|---|
| **Verified reviewer-error recall** | of adjudicated-real reviewer errors on the gold papers, the share an arm's findings match | tier 1 |
| **Precision** | of a random sample of an arm's findings, the share adjudicated real | tier 2 |
| **F1** | harmonic mean of the two above | derived |
| **Reference recall** | share of the (unadjudicated) reviewer reference matched — the pre-gold number | `score --mode reference` |
| **Novel rate** | share of an arm's findings matching no reviewer error | `score --mode reference` |
| **— of which LLM-corroborated** | novel findings also found by another arm/model | candidate universe |
| **Cross-arm agreement** | how much arms agree with each other | candidate universe |

All with **cluster-bootstrap CIs over papers**, and every arm compared to the
proposed one by **paired** bootstrap on shared resamples.

### 5.2 What NOT to compute

- **Any recall corrected by estimated reviewer coverage.** Reviewer coverage is
  not identifiable from this data (§1.2). The original plan to divide by it is
  off the table.
- **Capture–recapture population estimates.** N̂ = 70,192 is a diagnostic
  artefact, appendix only, never a result.
- **Latent-class reviewer sensitivity as a point estimate.** All three fits are
  degenerate; report the bracket [0.002, 0.671] and the degeneracy, or nothing.
- **Precision against the reviewer reference.** An unmatched finding is `novel`,
  not false; only adjudication converts one into the other.

### 5.3 How to phrase the headline

> "Of reviewer-reported errors that human adjudication confirmed, system X
> recovered R% (95% CI …). Of a random sample of system X's findings, P% were
> confirmed as real errors."

Both halves are directly measured. Neither requires knowing how many errors the
paper *actually* contains, which is the quantity this design cannot reach.

---

## 6. Tooling still needed

Small gaps between the current code and this plan:

1. **Tier-1/tier-2 splitter** — filter the gold pool by `reported_by`, and draw
   a random per-arm sample of findings into a separate sheet. ~40 lines in
   `tools/make_annotation_sheets.py` (`--only tiers`).
2. **Precision aggregator** (`tools/aggregate_precision.py`) — read the tier-2
   sheet, compute per-arm precision with bootstrap CIs, and merge with tier-1
   recall into the final table. ~60 lines, no API cost.

Written since the first draft of this plan, because sheets 2 and 3 had a
documented task but nothing to compute their result:

- `tools/score_cluster_eval.py` — intruder accuracy vs chance, Wilson interval.
- `tools/aggregate_adjudication.py` — reweighted per-stratum rates and the
  Path A / Path B decision.
**Verified already working:** `--match-threshold` is a global flag and
`reference`, `candidates`, `score` and `estimate` all build their matcher
through the same `_matcher_for(args)`, so Phase 2 threads the calibrated value
through without any change.

Neither gap blocks Phases 0–4. Build them during Phase 4, while the arms run.

---

## 7. Decision points

| when | question | if yes | if no |
|---|---|---|---|
| Phase 0 | `revised_during_review_rate` > 0.4? | consider re-running arms at `earliest_review` | report the number, move on |
| Phase 1 | is the F1 curve flat over a wide range? | report the recall range across the plateau as the result | use the best-F1 point |
| Phase 3 | intruder accuracy ≈ chance? | drop the embedding route to a negative result; taxonomy from the LLM route | report both routes with ARI |
| after pattern sheet | reweighted `H0/L3` real-error rate *p* | *p* > 0.5 → Path A (reviewer coverage is poor) | *p* < 0.2 → Path B (LLM arm is FP-heavy); between → report both channels' precision |
| Phase 7 | do the arms separate at 95% CI? | report the winner | report the null honestly — a well-powered null on 257 papers is publishable |

---

## 8. Annotation tools — the complete command reference

Every sheet has three steps: **generate → annotate → aggregate**. The aggregate
step is a real tool for all four sheets; none of them is analysed by hand.

Annotation rules, column semantics, allowed values and blinding for each sheet
are in the README § *Manual annotation*. This section is only the commands.

### Generate all four sheets

```bash
python tools/make_annotation_sheets.py --out annotation
```

Writes six files (four sheets plus three `*_key.csv` answer files that must not
be opened while annotating). Regenerate one at a time with `--only`:

```bash
python tools/make_annotation_sheets.py --only calibration --out annotation
python tools/make_annotation_sheets.py --only clusters    --out annotation
python tools/make_annotation_sheets.py --only patterns    --out annotation
python tools/make_annotation_sheets.py --only gold --gold-papers 125 --out annotation
```

Useful flags: `--per-stratum N` (patterns, default 40), `--calibration-per-band N`
(default 45), `--cluster-tasks N` (default 12 per cluster),
`--match-threshold T` (gold de-duplication), `--seed N`.

### Sheet 1 — matcher calibration

```bash
# generate
python tools/make_annotation_sheets.py --only calibration --out annotation
# ... annotate verdict__same_related_different ...
# aggregate
python tools/calibrate_matcher.py annotation/matcher_calibration.csv
```

Prints precision/recall/F1 of the matcher against your judgements at every
cut-off from 0.45 to 0.92, scored twice — once treating `related` as a match and
once not — and names the best-F1 threshold for each. Options: `--step 0.01` for
a finer sweep, `--low` / `--high` to change the range.

**Take from it:** the threshold `$T`, and whether to pass `--include-related`
everywhere downstream.

### Sheet 2 — cluster evaluation

```bash
# generate (after induction, so it samples the taxonomy you will report)
python tools/make_annotation_sheets.py --only clusters --out annotation
# ... mark exactly one `x` per task_id; y/n coherence on item A ...
# aggregate
python tools/score_cluster_eval.py annotation/cluster_evaluation.csv
```

Prints intruder accuracy with a **Wilson 95% interval**, chance (1/6 here),
per-cluster accuracy, and an explicit verdict — above chance, below chance, or
indistinguishable from it. Wilson rather than the normal approximation because
72 tasks is small enough for the latter to misbehave near the boundaries.

**Take from it:** whether the embedding partition is a taxonomy at all. If the
interval covers chance, report it as a negative result and take the paper's
taxonomy from the LLM-judge route.

### Sheet 3 — pattern adjudication (picks the research path)

```bash
# generate (after `run.py candidates`)
python tools/make_annotation_sheets.py --only patterns --out annotation
# ... adjudicate verdict__error_notanerror_unverifiable ...
# aggregate
python tools/aggregate_adjudication.py annotation/pattern_adjudication.csv
```

Prints per-stratum real-error rates with bootstrap CIs, the
**population-weighted** rate across all candidates (each stratum weighted by how
many candidates it actually contains — the sheet over-samples rare strata, so
unweighted rates would be wrong), and then the decision: the `H0/L3` rate *p*
mapped onto Path A / Path B / between, per §7.

It also warns when the interval straddles a decision boundary, meaning more of
that stratum should be adjudicated before the paper commits to a narrative.

**Take from it:** which story the paper tells.

### Sheet 4 — the gold standard (two tiers)

```bash
# generate — ONLY AFTER every arm has run (§2)
python tools/make_annotation_sheets.py --only gold --gold-papers 125 \
    --match-threshold $T --carry-over annotation/gold_test_set_subset125.csv

# split into the two tiers                       [tool to be written, §6]
python tools/make_annotation_sheets.py --only tiers --out annotation

# ... adjudicate both tiers ...

# tier 1 -> gold.jsonl -> recall
python tools/gold_from_csv.py annotation/gold_tier1.csv
python run.py score --mode gold --match-threshold $T \
    --restrict-papers output/benchmark/gold_papers.json

# tier 2 -> per-arm precision                    [tool to be written, §6]
python tools/aggregate_precision.py annotation/gold_tier2.csv
```

`--carry-over` copies verdicts already entered onto the regenerated sheet,
matched on `item_id` (which is derived from the underlying record, not from row
position), and reports any that no longer match because merging changed.

`gold_from_csv.py` keeps only `error` rows, drops rows marked as duplicates,
reuses the full untruncated record text rather than the CSV's display text, and
writes `gold_papers.json` — the list of exhaustively annotated papers that
`--restrict-papers` needs so unread papers do not become false positives.

### Cross-cutting

```bash
python tools/compare_matchers.py            # matcher sensitivity across scoring runs
python tools/paper_numbers.py --output-dir output --out NeurIPS_Paper_Source/numbers.tex
python tools/check_paper.py NeurIPS_Paper_Source
```

### Status of the tooling

| sheet | generate | aggregate | state |
|---|---|---|---|
| matcher calibration | `make_annotation_sheets --only calibration` | `calibrate_matcher.py` | ready |
| cluster evaluation | `make_annotation_sheets --only clusters` | `score_cluster_eval.py` | ready |
| pattern adjudication | `make_annotation_sheets --only patterns` | `aggregate_adjudication.py` | ready |
| gold tier 1 | `make_annotation_sheets --only gold` | `gold_from_csv.py` + `run.py score --mode gold` | ready |
| gold tier 2 | `--only tiers` | `aggregate_precision.py` | **to be written (§6)** |

Both aggregators were verified on simulated annotations before shipping: the
cluster scorer recovers a planted 40% skill level, and the adjudication
aggregator recovers planted per-stratum rates and fires its boundary warning
when the `H0/L3` interval straddles 0.5.

---

## 9. Critical path

```
Phase 1 (3 h annotation)  →  Phase 2 (compute)  →  Phase 3 (induce)
                                                         │
                                                         ▼
                                        Phase 4 (2,313 calls, the money)
                                                         │
                                                         ▼
                                         Phase 5 (build pools)
                                                         │
                                                         ▼
                                     Phase 6 (35 h annotation)  →  Phase 7
```

Everything hinges on Phase 1. **Three hours of pair annotation unblocks the
entire remainder**, and doing anything expensive before it risks having to redo
it at a different threshold.

The pattern-adjudication sheet (8 h) can run in parallel with Phase 4 and
determines what story the paper tells — worth starting as soon as Phase 2
finishes.
