# VERA — revised plan: paper verification *in the wild*

> Supersedes [PLAN.md](PLAN.md) as the statement of the **main contribution**.
> PLAN.md is not discarded: the task-centric taxonomy it defines
> (`config/taxonomy.yaml`, v0) becomes one of the **baseline taxonomies** this
> work evaluates *against*.

---

## 1. The change of direction

The original plan started from a taxonomy — modules anchored in existing
benchmarks — and then asked annotators to fill it in. That design bakes the
answer into the question: whatever the taxonomy does not name cannot be found,
and whatever it names will be found (annotators are obliging). Every reported
number is then conditional on a taxonomy that was never itself validated.

The revised contribution inverts this:

> **Do not pre-determine the error space. Recover it from the wild.**

Concretely: peer reviews of **unaccepted papers** are a large, naturally
occurring, expert-produced record of *things reviewers believed were wrong with
a paper*. We mine that record for **errors**, deliberately separating them from
the far more common **non-error objections** (novelty, significance, impact,
positioning, clarity, "more experiments would be nice"). The resulting error
set is *observed*, not stipulated.

From that observed set we can ask, in order:

1. **How much do reviewers agree on errors?** (reviewer-vs-reviewer coverage)
2. **How much do LLM verifiers recover?** (LLM-vs-reviewer coverage) and how
   much do they agree with each other? (LLM-vs-LLM coverage)
3. **How precise are the mined errors?** (small human-annotated subset)
4. **What is the actual structure of the error space?** (induce a taxonomy by
   clustering the observed errors, rather than declaring one)
5. **What do pre-defined taxonomies miss?** (map observed errors onto v0 and
   other published taxonomies; measure what falls outside, and what the
   taxonomy names but nobody ever reports)

### 1.1 Central claim

Pre-defined error taxonomies for scientific paper verification are
**mis-specified with respect to errors that actually occur**: they
over-articulate categories that are rare in practice, under-cover categories
that dominate, and — most importantly — their coverage failures are invisible
to any evaluation that uses the same taxonomy to collect the data. An
**empirically induced** taxonomy, recovered from reviewer-reported errors,
plus a **coverage measurement** against pre-defined taxonomies, makes the
mis-specification measurable.

### 1.2 What counts as an "error"

This is the load-bearing definition of the paper, so it is stated operationally
and used verbatim in every prompt (see `vera/wild/prompts.py`):

An **error** is a defect that makes some specific statement in the paper
**wrong, unsupported, or inconsistent** — such that a well-informed reader
would have to conclude "this, as written, is not correct". It is
*truth-apt*: one can in principle point at the paper (or at code, data, or
external literature) and settle it.

A **non-error objection** is a judgement about the paper's *value or
presentation* that could be fully granted while every statement in the paper
remains true: insufficient novelty, limited significance/impact, narrow scope,
missing (but not contradicted) experiments, poor writing, bad framing,
unfashionable topic, "out of scope for this venue".

Boundary cases are handled by explicit rules rather than intuition:

| Reviewer says | Verdict | Why |
|---|---|---|
| "Table 2 does not show the claimed +3 BLEU" | error | truth-apt, settled by the paper |
| "The baselines are outdated" | **non-error** | a value judgement about choice |
| "The baselines are tuned unfairly, which invalidates Table 2" | error | makes a specific reported comparison wrong |
| "This is not novel; see [X]" | **non-error** by default | novelty is a value judgement … |
| "The paper claims to be first, but [X] did it in 2019" | error | … unless the paper makes a *factual* priority claim |
| "More datasets would strengthen the paper" | **non-error** | additive wish |
| "Conclusions about generalisation don't follow from one dataset" | error | a stated conclusion is unsupported |
| "Section 3 is unclear" | **non-error** | presentation |
| "Section 3 contradicts Section 5" | error | internal inconsistency |

The mining step records **both** classes (`is_error: true/false` with a
`objection_kind`), because the error/non-error *ratio* and the disagreement
about where the line falls are themselves findings.

### 1.3 The "weak label" problem, honestly stated

A reviewer-reported error is a **claim about an error**, not a verified error.
Reviewers are wrong sometimes. We therefore keep three distinct notions and
never conflate them in the reporting:

- **reported error** — a reviewer (or an LLM reading the review) asserts it;
- **grounded error** — an independent pass locates the corresponding defect in
  the paper text itself;
- **confirmed error** — a human annotator, in the precision study, agrees it is
  a genuine error under the §1.2 definition.

Coverage numbers are reported at the *reported* level; precision comes from the
*confirmed* level and is used to discount coverage. Rejection itself is
**not** treated as a label — plenty of rejected papers contain no error at all,
and that base rate is one of the things we measure.

---

## 2. Study design

Four experiments over the same mined error pool.

### E1 — Reviewer coverage (how much do reviewers agree on errors?)

For each paper, mine errors **per reviewer, independently** (reviewer *i*'s
text only — no cross-contamination). Then align the free-text error sets across
reviewers and compute:

- pairwise **error-level Jaccard** and **mean pairwise coverage**
  (|A ∩ B| / |A|);
- how many distinct errors a paper has when reviewer sets are **unioned**, and
  the marginal contribution of the *k*-th reviewer (a saturation curve — does
  the 4th reviewer add anything?);
- the fraction of errors reported by **exactly one** reviewer (the
  "singleton rate"): if it is high, no single review is a usable ground truth,
  which is itself an argument against review-derived benchmarks that use one
  review;
- error/non-error ratio per reviewer and its variance across reviewers.

Alignment of free-text errors is the shared primitive (§3.3).

### E2 — LLM coverage (in-the-wild verification)

Two conditions, each run with ≥3 LLMs:

- **W (wild)** — the model sees **only the paper** and is asked to find errors
  under the §1.2 definition, with no taxonomy.
- **G (guided)** — the model sees the paper **and a pre-defined taxonomy**
  (v0 from `config/taxonomy.yaml`), and reports errors in the same free-text
  schema, additionally tagging the module it believes each error belongs to.

A third condition, **M (mining)**, is the review-derived pool from E1; it plays
the role of a (weak, incomplete) reference.

Measurements:

- **recall against reviewers**: |W ∩ M| / |M| and |G ∩ M| / |M|;
- **novel findings**: |W \ M| — errors no reviewer reported. These are the
  interesting cases and feed the precision study (E3): an LLM finding that no
  reviewer reported is either a false positive or a *miss by three experts*;
- **LLM–LLM agreement**: same alignment machinery across models — this is the
  LLM analogue of the reviewer agreement in E1, and the comparison of the two
  agreement levels is a headline number;
- **W vs G**: does giving a taxonomy help recall, or does it *narrow* the model
  onto taxonomy-shaped findings? The predicted (and interesting) result is that
  G has higher precision and *lower* coverage of the long tail, i.e. the
  taxonomy acts as a blinker. This is the direct experimental attack on
  pre-defined taxonomies.

### E3 — Precision (human annotation on a subset)

Sample ~150–250 mined errors, **stratified** by source (reviewer-mined,
W-found, G-found), by whether they were corroborated by another source, and by
the model's own confidence. Two annotators (the author + one other) judge each
against the §1.2 rubric:

- `genuine_error` / `non_error_objection` / `misread_of_the_paper` /
  `unverifiable_from_text`;
- plus, for reviewer-mined items, whether the *mining* step faithfully
  represented what the reviewer said (extraction fidelity, separate from
  whether the reviewer was right).

Report Cohen's kappa between annotators, precision per source, and use it to
produce **discounted coverage** in E1/E2. Annotation is done in a small CSV
round-trip (`output/wild/precision_sample.csv`) so no annotation tooling is
needed.

### E4 — Induced taxonomy vs. pre-defined taxonomies

Cluster the pooled error set (§3.4) two independent ways — LLM-judge and
embedding-based — and:

- compare the two partitions (ARI / NMI / V-measure) to show the induced
  structure is not an artefact of one method;
- name each cluster and report its **mass** (share of errors) and its
  **dispersion across papers/venues**;
- map every error onto v0 (`config/taxonomy.yaml`) and other published
  taxonomies via an LLM mapping pass that is allowed to answer `none`:
  - **outside-rate**: share of observed errors that no baseline module covers —
    the taxonomy's *miss*;
  - **dead-module rate**: baseline modules that never get assigned — the
    taxonomy's *over-articulation*;
  - **collision rate**: induced clusters that split across several baseline
    modules, or several induced clusters collapsing into one module — the
    taxonomy's *wrong granularity*;
- report the same three quantities for the induced taxonomy under
  cross-validation (induce on a paper split, map the held-out split) so the
  induced taxonomy is held to the same standard it judges others by.

Baselines to map against: v0 (this repo), SPOT's three-class scheme, and any
published paper-error taxonomy we can transcribe into the same YAML shape
(`config/baselines/*.yaml`).

---

## 3. Implementation

New code lives in `vera/wild/` (mining + verification + alignment) and
`vera/cluster/` (taxonomy induction). Nothing in the existing pipeline
(`annotate` → `aggregate` → `analyze`) is removed; it is retained as the
**guided/taxonomy baseline** arm of E2/E4.

### 3.1 Data: per-reviewer reviews

E1 requires reviewer-level isolation, but the loaders currently paste all
reviews into one `full_review` blob. The unified sample schema gains a
`reviews` list:

```json
{"paper_id": "...", "full_text": "...", "full_review": "...",
 "reviews": [{"reviewer_id": "R1", "text": "...", "scores": {...}}, ...],
 "metadata": {...}}
```

`full_review` stays for backwards compatibility with the existing pipeline.
PeerRead, OpenReview and JSONL loaders all populate `reviews`; the JSONL loader
falls back to splitting on the `### Review k` markers when the field is absent.

### 3.2 Extraction (`vera/wild/`)

One canonical record type, `ErrorRecord`, for everything downstream —
reviewer-mined, wild-found, guided-found — so alignment and clustering never
need to know where an error came from:

| field | meaning |
|---|---|
| `error_id` | stable hash of (paper, source, claim) |
| `paper_id`, `source` (`review`/`paper`), `source_id` (reviewer id / `paper`) |
| `extractor` | provider that produced it (`mock/a`, `openai/gpt-4o`, …) |
| `condition` | `mine` / `wild` / `guided` |
| `claim` | one-sentence statement of the error |
| `description` | 1–3 sentences of detail |
| `location` | section/table/equation pointer in the paper |
| `evidence` | verbatim quote (from review or paper) |
| `error_kind` | the extractor's **own free-text label** — the seed for induction |
| `is_error` | false ⇒ a non-error objection |
| `objection_kind` | when `is_error` is false: novelty / impact / clarity / … |
| `severity` | fatal / major / minor / cosmetic |
| `verifiability` | internal / external / computational |
| `confidence` | 0–1 |
| `module_id` | guided condition only: baseline module the extractor picked |

Prompts (all in `vera/wild/prompts.py`, all sharing the §1.2 definition
verbatim so the three conditions are commensurable):

- `build_mining_system_prompt()` — one reviewer's text → errors + non-errors.
  Explicitly forbids inventing errors not present in the review, and requires a
  verbatim quote per item (this is what E3 checks as extraction fidelity).
- `build_wild_verification_system_prompt()` — paper only, no taxonomy, no
  review. This is the "in the wild" verifier.
- `build_guided_verification_system_prompt(taxonomy)` — same, plus the baseline
  taxonomy and a `module_id` field. Deliberately identical in output schema so
  W and G are directly comparable.
- `build_matching_system_prompt()` — LLM judge for §3.3.
- `build_induction_system_prompt()` / `build_merge_system_prompt()` /
  `build_assignment_system_prompt()` — LLM-judge clustering (§3.4).
- `build_cluster_labeling_system_prompt()` — name an embedding cluster.
- `build_mapping_system_prompt(taxonomy)` — map an error onto a baseline
  taxonomy, with `none` always available.

Each system prompt carries a machine-readable `[VERA-TASK: <name>]` marker so
the offline `mock` provider can respond plausibly to every task and the whole
pipeline is testable with no API keys.

### 3.3 Alignment of free-text error sets

Everything in E1/E2 reduces to: *are these two free-text error statements the
same error?* Two interchangeable backends, selected by `--matcher`:

- **embedding** — cosine similarity over `claim + description` embeddings,
  greedy maximum-weight bipartite matching above a threshold (default 0.72,
  swept in the appendix);
- **llm** — a judge sees both sets and returns matched pairs with a
  same/related/different verdict; `related` is reported separately so the
  strictness of matching is visible rather than hidden in a threshold.

Both emit the same `MatchResult`, so all coverage metrics are computed once and
reported under both backends — agreement between the two is a robustness check.

### 3.4 Taxonomy induction (`vera/cluster/`)

Two independent routes over the pooled error statements.

**(a) Embedding-based** (`embeddings.py`, `algorithms.py`)

- Backends, in order of preference and all cached to `.npy`:
  `sentence-transformers` (default `all-MiniLM-L6-v2`), OpenAI
  `text-embedding-3-small`, and a dependency-light TF-IDF+SVD fallback so the
  route always runs.
- Algorithms: **k-means**, **agglomerative** (ward / average+cosine, with a
  dendrogram for the hierarchy), **HDBSCAN** (density — allows a genuine
  "noise" class, which matters: not every error belongs to a category),
  **DBSCAN**, **spectral**, **BIRCH**.
- Model selection: sweep *k* over a range, score with **silhouette**,
  **Calinski–Harabasz**, **Davies–Bouldin**; report the sweep, don't just take
  the argmax. Stability under bootstrap resampling (mean ARI across resamples)
  is the tie-breaker, since silhouette on text embeddings is weak evidence.
- Cluster naming: representative members (medoid + nearest neighbours) go to
  `build_cluster_labeling_system_prompt` for a name + description, giving an
  induced taxonomy in the same YAML shape as `config/taxonomy.yaml`.

**(b) LLM-judge** (`llm_cluster.py`)

Three passes, because the full pool will not fit one context:

1. **induce** — errors in shuffled batches of ~40 → per-batch candidate
   categories (id, name, criterion, member ids);
2. **merge** — candidate categories from all batches → a consolidated taxonomy
   (dedupe, merge near-synonyms, enforce a target size range, keep an
   `other` bucket);
3. **assign** — every error is assigned to a consolidated category (batched),
   with `other` and a confidence, so an assignment can decline.

Shuffling and running (1) with several seeds/models gives a stability estimate
for the LLM route matching the bootstrap for the embedding route.

**(c) Comparison** (`compare.py`) — ARI / NMI / V-measure / homogeneity /
completeness between the two induced partitions and against the baseline-module
assignment from §E4, plus a contingency table so the *where* of the
disagreement is inspectable, not just the *how much*.

### 3.5 CLI

```bash
# 1. mine errors from each review separately
python run.py mine   --provider openai --provider claude --max-samples 200

# 2. in-the-wild verification (paper only) and guided (taxonomy) verification
python run.py verify --condition wild   --provider openai --provider claude
python run.py verify --condition guided --provider openai --provider claude

# 3. coverage: reviewer↔reviewer, LLM↔reviewer, LLM↔LLM
python run.py coverage --matcher embedding
python run.py coverage --matcher llm --provider claude

# 4. induce a taxonomy, both ways, and compare
python run.py cluster --algorithm kmeans --k-range 4:30 --embedder sentence-transformers
python run.py induce  --provider claude
python run.py compare-clusters

# 5. what do pre-defined taxonomies miss?
python run.py map-baseline --taxonomy config/taxonomy.yaml --provider claude

# 6. sample for human precision annotation
python run.py precision-sample --n 200

# everything (offline smoke test, no API keys)
python run.py wild --provider mock:a --provider mock:b --provider mock:c --max-samples 5
```

Outputs under `output/wild/`:

| file | content |
|---|---|
| `errors.jsonl` | every `ErrorRecord` from every condition (resumable) |
| `coverage.json` | E1/E2 metrics, per matcher backend |
| `matches.jsonl` | the alignments themselves, for inspection |
| `clusters_embedding.json`, `clusters_llm.json` | the two partitions + sweeps |
| `induced_taxonomy.yaml` | the induced taxonomy, in `config/taxonomy.yaml` shape |
| `cluster_comparison.json` | ARI/NMI/contingency between routes |
| `baseline_coverage.json` | outside-rate, dead modules, collisions per baseline |
| `precision_sample.csv` | stratified sample for human annotation |

---

## 4. Threats to validity (to be addressed in the paper, not hidden)

- **Reviews are not ground truth.** Handled by the three-level distinction in
  §1.3 and by E3; coverage is never reported as recall against truth.
- **Rejected-only sampling.** Rejected papers over-represent errors and
  over-represent harsh reviewers. Mitigation: run the same pipeline on a
  matched set of *accepted* papers' reviews (`--include-accepted`) and report
  the error rate difference; if accepted papers show a comparable error rate,
  the "rejection ⇒ error" reading is dead and we say so.
- **The mining LLM is itself a taxonomy.** An LLM asked to extract "errors"
  imports its own priors about what an error is. Mitigation: ≥3 mining models,
  report per-model error/non-error ratios and the agreement between them
  (E1 measures reviewer agreement *through* a model, so model variance is a
  confound that must be shown to be smaller than reviewer variance).
- **Circularity in E4.** The induced taxonomy is induced from the same errors
  it is then evaluated on. Mitigation: the paper-level cross-validation split
  described in E4.
- **Venue and field skew.** ICLR/NeurIPS-style ML venues dominate the available
  data; the induced taxonomy is a taxonomy of *ML paper errors*. State this as
  a scope limitation rather than claiming generality.
- **PDF extraction quality.** Errors located in figures/tables are
  systematically under-recoverable from extracted text; expect the induced
  taxonomy to under-weight figure errors relative to reality, and report the
  extraction-loss rate.

## 5. Sequencing

1. per-reviewer loaders + `ErrorRecord` + mining/wild/guided prompts ✅ first
2. extraction pipeline over a 20-paper pilot, 3 models — sanity-read the output
   by hand before scaling (the error/non-error boundary is where this fails)
3. alignment + coverage (E1, E2)
4. clustering, both routes + comparison (E4a)
5. baseline mapping (E4b)
6. precision study (E3) on the pilot + scaled pool
7. scale to the full corpus; write up
