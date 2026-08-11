# VERA — scientific paper verification *in the wild*

VERA studies paper verification without pre-declaring what an error is.
Peer reviews of **unaccepted papers** are a large record of things experts
believed were wrong with a paper; VERA mines that record for **errors**,
carefully separated from the far more common **non-error objections** (novelty,
significance, scope, clarity), and then:

1. measures how much **reviewers agree** with each other on errors;
2. measures how much **LLM verifiers** recover of those errors, how much they
   agree with each other, and what they find that no reviewer reported;
3. **induces** a taxonomy by clustering the observed errors — two independent
   ways, LLM judge and embeddings;
4. measures what **pre-defined taxonomies miss**: how many observed errors fall
   outside them, how many of their categories nothing ever lands in, and where
   their granularity is wrong;
5. and, as the headline experiment, compares **four error-detection systems on a
   held-out test set** — zero-shot, guided by PaperAudit, guided by SPOT, and
   guided by the induced taxonomy — differing only in the guidance given. See
   [The benchmark route](#the-benchmark-route-four-systems-on-a-held-out-test-set).

The full design, including the operational definition of "error", the study
design and the threats to validity, is in **[REVISED_PLAN.md](REVISED_PLAN.md)**.

The earlier task-centric taxonomy ([PLAN.md](PLAN.md),
[`config/taxonomy_task_based.yaml`](config/taxonomy_task_based.yaml)) is
**retained as a baseline** — it is one of the pre-defined taxonomies being
evaluated, and it drives the `guided` verification condition and the legacy
weak-label pipeline.

## Taxonomies

Three pre-defined taxonomies ship in `config/`, all in the same YAML schema and
interchangeable wherever a `--taxonomy` is taken. Pass a path or the short name:

| short name | file | modules | origin |
|---|---|---|---|
| `task_based` | `config/taxonomy_task_based.yaml` | 10 | VERA v0 — each module anchored in an existing verification subtask/benchmark (PLAN.md) |
| `paperaudit` | `config/taxonomy_paperaudit.yaml` | 8 | the PaperAudit-Bench corruption types |
| `spot` | `config/taxonomy_spot.yaml` | 6 | the SPOT error categories |

The `paperaudit` and `spot` files are YAML translations of the JSON originals
kept beside them; `id`, `name` and `source_description` are verbatim, and the
remaining fields (dimension tags, examples, review signals) are VERA-side
annotations added for schema parity — the file headers say which is which.

## Auditing a single paper

Independent of the corpus pipeline: give it one paper and a taxonomy, and it
audits the paper against every module of that taxonomy with one or more models.

```bash
# one paper, three models, the PaperAudit taxonomy
python run.py audit --paper paper.pdf --taxonomy paperaudit \
    --provider claude --provider openai --provider gemini

# a LaTeX source tree, one model, pinning the exact model id
python run.py audit --paper NeurIPS_Paper_Source --taxonomy spot \
    --provider claude:claude-opus-4-5

# a directory of PDFs — each is audited separately
python run.py audit --paper papers/ --taxonomy task_based --provider openai

# offline dry run of the whole path, no API keys
python run.py audit --paper paper.pdf --provider mock:a --provider mock:b
```

Models run concurrently and one failure does not lose the audit. Each model
also reports, per module, whether it found something, found nothing, or
considers the module inapplicable — so a silent module is distinguishable from
a clean one. With two or more models the findings are aligned across models
(`--matcher embedding|llm`, `--no-consensus` to skip), and the report leads
with the errors that more than one model found independently.

Written to `output/audit/<paper_id>/`:

| file | contents |
|---|---|
| `report.md` | the audit: summary, corroborated findings, findings by module, module coverage |
| `audit.json` | the whole result, per model, including coverage and timings |
| `findings.jsonl` | one `ErrorRecord` per line — the same schema the corpus stages emit, so audit findings feed straight into `coverage`, `cluster` or `map-baseline` |
| `raw/<model>.txt` | the unparsed replies, for debugging a bad run |

## Installation

```bash
pip install -r requirements.txt
# optional, for local embeddings (otherwise: OpenAI → TF-IDF → hashing)
pip install sentence-transformers
```

Set the API keys for the models you want to use (any subset works):

```bash
export OPENAI_API_KEY=...       # openai
export ANTHROPIC_AUTH_TOKEN=... # claude
export GEMINI_API_KEY=...       # gemini
export DEEPSEEK_API_KEY=...     # deepseek
```

## Datasets

Filtered to **rejected** papers by default (`--include-accepted` disables this;
running the pipeline on accepted papers too is one of the validity checks in
REVISED_PLAN.md §4).

| name | source | notes |
|---|---|---|
| `peerread` | [PeerRead](https://github.com/allenai/PeerRead) on disk | default; `--data-root data/PeerRead-master/data` |
| `openreview` | OpenReview API v2 (live, cached) | ICLR 2024/2025 rejected submissions with public reviews; PDFs parsed with pypdf. Needs a free account: `OPENREVIEW_USERNAME`, `OPENREVIEW_PASSWORD` |
| `jsonl` | any pre-converted JSONL | NLPeer, ASAP-Review, … in the unified schema below |

```bash
curl -L -o data/peerread_master.zip https://github.com/allenai/PeerRead/archive/master.zip
unzip -q data/peerread_master.zip -d data/
```

Unified sample schema. **`reviews` is per reviewer** — reviewer isolation is
what makes reviewer-vs-reviewer agreement measurable; `full_review` is the
concatenation, kept for the legacy pipeline:

```json
{"paper_id": "...", "full_text": "...", "full_review": "...",
 "reviews": [{"reviewer_id": "R1", "text": "...", "scores": {}, "cdate": 1700000000000}],
 "metadata": {"conference": "...", "accepted": false, "title": "...", "forum_id": "..."}}
```

## Where things live

The dataset and the analysis are separate directories, because they are
different kinds of thing: one costs an LLM call per record to produce, the other
is recomputed from it in minutes.

```
data/VERA/                      # THE DATASET — expensive, append-only
  error.jsonl                   #   mined reviewer errors (condition `mine`)
  error.units.jsonl             #   its resume ledger
  zeroshot_error.jsonl          #   taxonomy-free LLM findings (condition `wild`)
  zeroshot_error.units.jsonl
  guided_error.jsonl            #   taxonomy-guided findings, if that stage is run

output/                         # DERIVED — safe to delete and rebuild
  wild/reference.jsonl          #   the aggregated reviewer reference
  wild/evaluation.{json,md}     #   verifiers vs the reference
  wild/clusters_*.json          #   induced taxonomy
  benchmark/                    #   split, arm predictions, scores
  audit/                        #   single-paper audits
```

`rm -rf output` therefore cannot destroy weeks of API spend. Override with
`--data-dir` / `--output-dir`.

Earlier runs wrote everything into one `output/wild/errors.jsonl`; split it into
the layout above with:

```bash
python tools/migrate_dataset.py --check   # report the counts, write nothing
python tools/migrate_dataset.py           # copy into data/VERA/ (never overwrites)
```

### The zero-shot findings serve two purposes

`data/VERA/zeroshot_error.jsonl` is written by `verify --condition wild` and is
used twice:

1. **As the LLM-versus-human comparison** in the dataset description — how the
   errors an LLM finds reading the paper alone compare with those human
   reviewers reported (`evaluate`, and the descriptive counts in
   `tools/paper_numbers.py`).
2. **As the benchmark's zero-shot arm.** The `wild` condition and the zero-shot
   arm are the same system — same prompt, same absence of a taxonomy, same
   output schema — so `score` relabels these records as the `zeroshot` arm
   instead of paying for an identical call. Pass `--no-wild-zeroshot` to
   suppress that, and note that if `benchmark` was itself run with
   `--arm zeroshot`, the existing arm wins and the corpus findings are not
   added on top.

## Running the in-the-wild pipeline

```bash
# Offline end-to-end smoke test — no API keys needed
python run.py wild --provider mock:a --provider mock:b --max-samples 5

# 1. mine errors from each review separately (3 models = 3 readings per review)
python run.py mine --provider openai --provider claude --provider gemini --max-samples 200

# 2. LLM verification of the paper: without and with a taxonomy
python run.py verify --condition wild   --provider openai --provider claude
python run.py verify --condition guided --provider openai --provider claude

# 3. build the reviewer reference: aggregate 'mine' across mining models,
#    then across reviewers (this is what the verifiers are scored against)
python run.py reference --reference-agreement majority

# 4. score every verifier against it, with a leave-one-reviewer-out human baseline
python run.py evaluate

# 5. symmetric alignment of all streams: reviewer agreement, saturation (E1, E2)
python run.py coverage --matcher embedding
python run.py coverage --matcher llm --judge-provider claude   # robustness check

# 6. induce a taxonomy, both ways, and compare the two partitions.
#    --split-role train once a split exists (see the benchmark route): the
#    taxonomy must not be induced from papers it will later be scored on.
python run.py cluster --split-role train --algorithm kmeans --k-range 4:30 --unit distinct
python run.py induce  --split-role train --judge-provider claude --unit distinct
python run.py compare-clusters

# 7. what do the pre-defined taxonomies miss? (repeatable — one report each)
python run.py map-baseline --judge-provider claude \
    --baseline-taxonomy task_based --baseline-taxonomy paperaudit \
    --baseline-taxonomy spot

# 8. stratified sample for the human precision study (E3)
python run.py precision-sample --precision-n 200
```

Every extraction stage is **resumable** (rerun to continue; `--no-resume`
starts fresh, moving previous output to `.bak`). `--provider name:model` makes
each (provider, model) pair a distinct extractor, e.g.
`--provider openai:gpt-4o --provider openai:gpt-4o-mini`.

### The reviewer reference, and what the verifiers are scored against

`mine` produces one record per (paper, reviewer, **mining model**): three models
reading one review produce three readings of it. Those are not three pieces of
evidence about the paper — they are three noisy transcriptions of one claim.
Feeding them straight into a comparison triples every reviewer who was read
consistently and lets a single model's misreading enter the ground truth.

`reference` therefore aggregates in two passes, and the order is the point:

1. **group by reviewer, align across mining models** — *what did this reviewer
   actually report?* An item enters the reference when enough models
   independently read it out of that review (`--reference-agreement
   union|majority|all`, default `majority`; with two models "majority" means
   both). Whether an item is an error or a non-error objection is voted on too,
   since models disagree about that.
2. **group by paper, align across reviewers** — *which distinct errors does this
   paper have?* Support is now counted in reviewers, which is the unit that
   carries evidential weight.

`evaluate` then scores each verification stream (one model in one condition)
against that reference. Three things it deliberately does:

- matching is **bipartite, stream against reference** — unlike the corpus-wide
  union-find in `coverage`, a verifier can never merge two reference errors or
  otherwise alter what it is being scored against;
- unmatched findings are reported as **`novel`, never as false positives** —
  the reviewer pool is incomplete, so only the precision study can split novel
  into correct and wrong;
- human and model are compared **leave-one-reviewer-out**: for each reviewer,
  the target is the reference restricted to what the *other* reviewers reported,
  and both that reviewer and every model are scored against the same target.
  That table is the only strictly like-for-like human/LLM number in the output.

`reference_report.json` also reports what each aggregation policy *would* have
kept, so the sensitivity of every downstream number to that choice is visible
without re-running.

The exact mechanics — matcher thresholds, the vote denominators, what happens to
non-error objections, and how a reference entry becomes a scoring target — are
spelled out under
[How the mined reviewer errors become the benchmark targets](#how-the-mined-reviewer-errors-become-the-benchmark-targets).
`evaluate` and `score` consume the same reference; they differ in that
`evaluate` scores the corpus-wide `wild`/`guided` conditions on all papers,
while `score` scores the benchmark arms on the held-out test papers only.

## The benchmark route: four systems on a held-out test set

The core experiment of the paper (PAPER_PLAN §4) compares four systems that
differ **only** in the guidance they are given:

| arm | system |
|---|---|
| `zeroshot` | no taxonomy — the LLM reports errors in its own terms |
| `paperaudit` | guided by the eight PaperAudit-Bench corruption types |
| `spot` | guided by the six SPOT categories |
| `induced` | guided by the taxonomy induced from the **training** papers |

This is a **separate route** from the corpus stages, and deliberately so. The
reviewer reference is built from `mine` records in `output/wild/`; the systems
scored *against* that reference write to `output/benchmark/`, run on test papers
only, and can never contaminate what they are measured by.

### The five commands

Assumes `mine` and `reference` have already run (steps 1 and 3 of the pipeline
above) — the benchmark scores systems against the mined reviewer errors, so
those have to exist first.

```bash
python run.py split --test-ratio 0.3 --induction-sample 200
python run.py induce --split-role train --judge-provider claude
python run.py benchmark --arm paperaudit --arm spot --arm induced \
    --provider claude --provider openai --provider deepseek --concurrency 4
python run.py score --mode reference
python run.py score --mode gold --gold output/benchmark/gold.jsonl
```

`zeroshot` is not in the `--arm` list above because it already exists:
`score` picks it up from `data/VERA/zeroshot_error.jsonl` (see above). Add
`--arm zeroshot` only if you want it re-run under the benchmark.

**1. `split`** — freezes the train/test division over the mined papers and
writes `output/benchmark/split.json`. Every paper is assigned by a hash of its
id, so the split does not depend on iteration order and is **stable as the
corpus grows**: a paper already in train stays in train, and a later scrape only
assigns the new papers. `--induction-sample 200` records a random 200 training
papers for taxonomy induction (PAPER_PLAN §3.2 — categorical themes saturate
long before the corpus does, so extraction on the remaining training papers is
redundant spend). Re-running with a different `--test-ratio` or `--seed` is
**refused** unless you pass `--reseed`, because a split that silently changed
between induction and scoring would leak the test set into the taxonomy.

**2. `induce --split-role train`** — induces the bottom-up taxonomy and writes
`output/wild/induced_taxonomy.yaml`. `--split-role train` is the leakage guard:
it filters the error pool to training papers before clustering, so the proposed
taxonomy never sees a test paper. Drop the flag and you are inducing categories
from the same papers you later score on. (`cluster --split-role train` does the
same for the embedding route, used as the cross-check on the induced categories
rather than as the arm itself.)

**3. `benchmark`** — runs every (test paper × arm × model). One LLM call per
cell, appended to `output/benchmark/predictions.jsonl` with a resume ledger
beside it. Each record carries its arm in `variant` **and** in `source_id`,
which puts the arm inside the resume key — without that, running a second arm
would be skipped wholesale as "already done" and the two arms' findings would be
indistinguishable in storage. Arms differ *only* in the taxonomy block of the
system prompt: same paper text, same definition of an error, same output schema,
same decoding parameters, and the zero-shot arm uses the identical prompt
skeleton with that block removed. `--arm` also accepts a taxonomy path, so
adding a fifth baseline is a flag rather than a code change. The `induced` arm
**errors out** if step 2 has not run, rather than quietly dropping your proposed
system from the comparison.

**4. `score --mode reference`** — scores each arm against the mined reviewer
errors restricted to the test papers, giving **recall** (how much of what
reviewers reported the system recovered) and **novel rate** (findings matching
no reviewer error). Available as soon as `reference` has run. Unmatched findings
are reported as *novel*, never as false positives: the reviewer pool is
incomplete, so a finding no reviewer made may be a real error nobody caught.

**5. `score --mode gold`** — the same comparison against the manually verified
test set, which is what yields **Precision, Recall and F1** (PAPER_PLAN §4).
Gold is `output/benchmark/gold.jsonl`, one `ErrorRecord` JSON per line (the same
schema as `errors.jsonl`), and is treated as *exhaustive for its papers*: a
finding matching nothing is a false positive, a gold error nothing matched is a
false negative. Run it once the adjudication of the test papers exists; until
then step 4 is the honest number.

### How the mined reviewer errors become the benchmark targets

This is the part that decides what "recall" means, so it is worth being exact
about. `mine` emits one record per **(paper, reviewer, mining model)** triple:
with 3 models and 3 reviewers, one paper produces 9 readings. Those are *not* 9
pieces of evidence — they are 3 reviewers transcribed 3 times each. `reference`
collapses them in two passes (`vera/wild/reference.py`), and the benchmark then
consumes the result.

**Pass 1 — within one reviewer, align across mining models.** *What did this
reviewer actually report?* For each (paper, reviewer), the records are grouped
by mining model and aligned pairwise between models. The embedding matcher calls
two items **the same** at cosine ≥ `--match-threshold` (0.72) and **related** at
≥ `--related-threshold` (0.60); only `same` merges them unless you pass
`--include-related`. Accepted pairs are merged transitively into one item per
distinct claim.

Each merged item then faces a vote:

- **Support** = the number of *distinct models* that reported it. The
  denominator is the number of models that actually **ran** on that review,
  read from the work-unit ledger `errors.units.jsonl` — not the number that
  happened to report something, so a model that ran and legitimately found
  nothing still counts as a vote against. (If the ledger has no entry for that
  review, it falls back to the models observed in the records, which is the
  weaker denominator — keep the ledger alongside `errors.jsonl`.)
- **`--reference-agreement`** sets the bar: `union` keeps everything (support
  ≥ 1), `majority` (the default) needs ⌈m/2⌉ of the m models that ran — with
  m = 2 that means **both**, since 1-of-2 is no corroboration at all — and `all`
  needs unanimity.
- **Error vs non-error is voted separately.** An item is an error if at least
  half its members called it one (ties count as error). Models genuinely
  disagree about this; the rate is reported as `is_error_split_vote_rate`.
- Items below the bar, and items voted non-error, are dropped from the
  reference. Non-error objections are excluded entirely — the benchmark scores
  error detection, not objection detection.
- The surviving item's **representative** is its highest-confidence member
  (ties broken by longer description); severity and verifiability are the modal
  values across members, and confidence is their mean.

**Pass 2 — within one paper, align across reviewers.** *Which distinct errors
does this paper have?* The surviving per-reviewer items are grouped **by
reviewer** and aligned with the same matcher. Now support is counted in
reviewers, which is the unit that carries evidential weight: two models agreeing
is a fact about transcription, two reviewers agreeing is evidence. Each merged
group becomes one `ReferenceError` in `output/wild/reference.jsonl`, carrying
`reviewers`, `extractors`, all `member_ids`, and a `representative_id` pointing
at one concrete record in `errors.jsonl`.

**At scoring time.** `score` loads `reference.jsonl`, keeps the entries whose
`paper_id` is in `split.test` **and** whose `is_error` is true, and resolves each
`representative_id` back to its `ErrorRecord` in `errors.jsonl`. Those resolved
records — one per distinct reviewer-reported error of a test paper — are the
**targets**. An arm's findings for a paper are matched against that paper's
targets **bipartitely and one-to-one**: each finding matches at most one target
and each target absorbs at most one finding, and the match is against the
targets only, never merged into them, so no system can alter the target set it
is scored against. A test paper on which an arm produced findings but reviewers
reported no error is still included, with an empty target list, so those
findings count as novel instead of vanishing from the denominator.

Then, per arm: `recall = matched targets / targets`,
`novel_rate = (findings − matched) / findings`; in gold mode the same one-to-one
matching gives `precision = TP / findings`, `recall = TP / gold`, and their
harmonic mean.

`reference_report.json` records what **each** agreement policy would have kept
(`n_kept_by_policy`), so the sensitivity of every downstream number to that
choice is inspectable without re-running anything.

### Statistics

Both modes report **cluster-bootstrap confidence intervals over papers**
(`--bootstrap`, default 1000 draws): papers are resampled with replacement and
the metric recomputed from per-paper counts. Papers, not predictions, are the
independent unit — findings within one paper are strongly correlated, since a
model that misreads a paper misreads it repeatedly — so resampling predictions
independently would understate the variance.

Every arm is also compared to `--proposed-arm` (default `induced`) by a
**paired** bootstrap on the *same* resampled paper sets, reported as a
difference, a CI and a two-sided bootstrap p-value. Pairing cancels the
between-paper variance the arms share, which is what makes a few-point
difference testable at this test-set size. Bootstrapping costs no API calls.

> **Calibrate `--match-threshold` before quoting any recall.** Every number here
> is conditional on when the matcher calls two differently-worded statements the
> same error. On the first run, zero-shot recall against the reference moved
> **0.039 → 0.126 → 0.156** as the threshold went 0.72 → 0.62 → 0.55, a 4×
> swing driven by an alignment hyperparameter rather than by the systems. The
> corroboration numbers move with it for the same reason. Fix the threshold
> against human judgement on a sample of candidate pairs — or use
> `--matcher llm`, which decides sameness semantically — and report the
> sensitivity. A default cosine cut-off is not a measurement.

Every `score` run also writes a per-matcher archive
(`scores_<mode>_<variant>.json`) beside the canonical file, so an `llm` run does
not overwrite an `embedding` one. `python tools/compare_matchers.py` prints them
side by side — that table is what belongs in the paper, not a single row:

```bash
python run.py score --mode reference                                   # embedding @0.72
python run.py score --mode reference --match-threshold 0.62
python run.py score --mode reference --matcher llm --judge-provider claude
python tools/compare_matchers.py
```

The LLM matcher caches every judgement to `output/wild/cache/llm_matcher/`,
keyed by the exact pair of item sets, so re-runs and crash-resumes cost
nothing.

### Outputs (`output/benchmark/`)

| file | content |
|---|---|
| `split.json` | the frozen train/test split and the induction sample; changing it needs `--reseed` and invalidates every result computed against it |
| `predictions.jsonl` | every arm's findings, one `ErrorRecord` per line, with `variant` = the arm |
| `predictions.units.jsonl` | resume ledger, one row per completed (paper, arm, model) cell |
| `arms.json` | what each arm was: taxonomy source and module ids |
| `scores_reference.{json,md}` | recall / novel rate per arm, with CIs and paired comparisons |
| `scores_gold.{json,md}` | Precision / Recall / F1 per arm, same statistics |

## Which version of the paper the models read

Applies to every stage that reads a paper: `verify`, `benchmark` and `audit`.

OpenReview submissions are revised. `/pdf?id=<forum>` returns the revision that
is current **today**, which for a rejected ICLR paper is usually a post-rebuttal
version the reviewers never saw — so verifying it against errors mined from
those reviews compares a model's reading of one document with humans' reading of
another, and every error the authors fixed becomes a spurious miss.

`vera/data/versions.py` resolves the revision from the review timestamps
(`--paper-version`, default `earliest_review` = the last revision at or before
the *first* review, i.e. the version every reviewer certainly had; also
`latest_review`, `submission`, `current`). The PDF is downloaded to a temporary
file, its text extracted, and the PDF deleted — `--keep-pdfs DIR` keeps them,
`--no-text-cache` also discards the extracted text.

**Reviewers do not always read the same version.** Authors can revise while
reviews are being written, so this is measured rather than assumed: every paper
carries `revised_during_review`, true when a PDF revision landed strictly
between the first and last review, and each error record carries the version it
was produced against.

```bash
# how often did reviewers of a paper see different versions?
python run.py versions --dataset openreview --paper-version earliest_review

# same, but also download and cache the text of each resolved revision
python run.py versions --dataset openreview --prefetch --keep-pdfs data/pdfs
```

`--unit distinct` clusters one representative per *aligned distinct error*
instead of every individual report, so a category's size reflects how often the
error occurs rather than how many streams happened to report it. It needs
`coverage` to have run first.

## Outputs of the in-the-wild pipeline (`output/wild/`)

| file | content |
|---|---|
| `reference.jsonl` | **the reviewer reference**: one entry per distinct reviewer-reported error, de-duplicated across mining models then across reviewers, with reviewer and extractor support |
| `reference_report.json` | how much the mining models agreed on what each reviewer said, and what each aggregation policy would keep |
| `evaluation.json`, `evaluation.md` | every verifier's recall of the reference, novelty rate, breakdowns, ensemble pooling, and the leave-one-reviewer-out human comparison |
| `paper_versions.json` | which PDF revision each paper resolved to, and how often reviewers saw different versions |
| `components.jsonl` | the distinct errors of each paper, with the streams that reported each |
| `matches.jsonl` | the alignments themselves, for inspection |
| `coverage_<matcher>.json` | E1/E2: reviewer agreement, singleton rate, saturation curve, LLM recall/novelty, wild-vs-guided |
| `clusters_embedding.json` | embedding partition + the whole k sweep + stability |
| `clusters_llm.json`, `induced_taxonomy.yaml` | LLM-induced taxonomy and assignments |
| `cluster_comparison.json` | ARI/NMI/contingency between the two routes |
| `baseline_coverage.json` | outside-rate, dead modules, granularity mismatch, per baseline taxonomy |
| `precision_sample.csv` | stratified sample for human annotation (fill in `verdict`) |

## Clustering options

Two independent induction routes, deliberately not merged:

**Embedding route** (`python run.py cluster`)

- `--embedder auto | sentence-transformers | openai | tfidf | hashing`
  (`auto` falls back down that chain; `hashing` always works but its clusters
  are not semantically meaningful and it says so)
- `--algorithm kmeans | agglomerative | agglomerative_cosine |
  agglomerative_threshold | spectral | birch | dbscan | hdbscan`
- `--k-range 3:26` sweeps k and scores it with silhouette, Calinski-Harabasz
  and Davies-Bouldin; `--selection-criterion` picks one, but the **whole sweep
  is written out** — internal indices are weak evidence on text embeddings.
  Bootstrap stability (mean ARI over resamples) is reported as a tie-breaker.
- clusters are named by an LLM from their medoid neighbourhoods
  (`--no-cluster-labels` to skip), which may also declare a cluster incoherent.

**LLM-judge route** (`python run.py induce`)

Three passes — induce candidate categories per batch, merge them into one
taxonomy, assign every error — with `--induce-batch-size` and `--seed`. Running
it twice with different seeds and comparing with `compare-clusters` estimates
the route's stability.

## The taxonomy baseline (PLAN.md)

The original per-module weak-labeling pipeline is unchanged and still runs:

```bash
python run.py all --provider openai --provider claude --max-samples 50
```

producing `output/annotations.jsonl`, `weak_labels.jsonl`, `agreement.json`
and `report.md` — one label per paper × taxonomy module × annotator,
majority-voted with Fleiss' kappa.

## Writing up

The manuscript in `NeurIPS_Paper_Source/` never contains a hand-typed number.

```bash
python tools/paper_numbers.py --output-dir output --out NeurIPS_Paper_Source/numbers.tex
python tools/check_paper.py NeurIPS_Paper_Source
```

`paper_numbers.py` reads the pipeline outputs — corpus counts, the reference
report, the evaluation, the induced taxonomy, baseline coverage, paper versions
and the benchmark scores — and writes `numbers.tex` as LaTeX macros that
`main.tex` inputs. A quantity whose stage has not run yet is emitted as
`\VeraTBD`, which renders as a red **[TBD]**: an unfinished experiment shows up
in the draft instead of silently reading as a result. Re-run it after any stage
finishes and the paper updates.

`check_paper.py` is the substitute for a LaTeX build when no toolchain is
installed: it flags `\Vera*` macros used but never defined (an undefined control
sequence would kill the build), citation keys with no bib entry, dangling
`\ref`s, Markdown left in the LaTeX, and leftover `[1, 2]` placeholder
citations, and it counts how many quantities are still TBD.

## Repository layout

```
REVISED_PLAN.md             # the in-the-wild study design (main contribution)
PLAN.md                     # the earlier taxonomy-first plan (baseline arm)
config/taxonomy_*.yaml      # the pre-defined taxonomies (see "Taxonomies")
vera/taxonomy.py            # taxonomy discovery: short name or path -> modules
vera/audit/                 # single-paper audit: prompts, runner, report
vera/paths.py               # the dataset layout (data/VERA/) vs output/
vera/data/                  # dataset registry: peerread, openreview, jsonl;
                            #   document.py loads one paper (PDF/text/LaTeX);
                            #   versions.py resolves the reviewed PDF revision
vera/providers/             # LLM backends (openai, claude, gemini, deepseek, mock)
vera/wild/                  # error records, prompts, extraction, alignment,
                            #   reference building, evaluation, baseline
                            #   coverage, precision sampling
vera/benchmark/             # the four-arm comparison: frozen split, arms,
                            #   scoring with bootstrap CIs
tools/paper_numbers.py      # regenerate the paper's numbers from output/
tools/check_paper.py        # static checks on the LaTeX (no toolchain needed)
tools/migrate_dataset.py    # split a legacy output/wild/errors.jsonl into data/VERA/
tools/compare_matchers.py   # matcher-sensitivity table across scoring runs
vera/cluster/               # embeddings, clustering algorithms, LLM induction,
                            #   partition comparison
vera/pipeline/              # legacy taxonomy-guided annotation pipeline
vera/aggregate/             # weak-label aggregation + agreement metrics
vera/analysis/              # report generation for the baseline arm
run.py                      # CLI for both lines of work
```

## Notes on interpretation

- Reviewer-reported errors are **claims about errors**, not verified errors.
  Coverage is reported against this weak reference and discounted by measured
  precision; it is never called recall against truth.
- The reviewer pool is incomplete — see the saturation curve in
  `coverage_*.json`. If it has not flattened, "recall vs reviewers" understates
  what a verifier found.
- Alignment is transitive (connected components) while matching is not, so
  chains of plausible links can over-merge; `transitive_merge_rate` reports how
  often components were formed by more than one edge.
