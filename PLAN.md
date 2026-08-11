## Reframing your idea in task-centric terms

Your direction is very natural: instead of starting from an abstract error taxonomy and then trying to operationalise it, start from **existing tasks, benchmarks, and tools** that already “pin down” specific error types, and then **lift** these into a modular paper-verification taxonomy.

Put differently:

- Each existing benchmark/tool = a *concrete subtask* with:
  - An input/output format
  - A notion of correctness / error
  - Empirical results and failure modes

- Your taxonomy = a structured catalogue of these subtasks, plus the **mapping** from subtask-level error to “paper-level error”.

- Your agentic framework = an orchestrator that calls the relevant “skills” (SciClaimEval, theorem prover, citation checker, etc.), then integrates their judgments into a unified verdict on the paper.

Below, I’ll (1) outline the main classes of subtasks/benchmarks you can use as anchors; and (2) sketch how to turn them into a principled, modular taxonomy and agentic framework.

***

## 1. Anchoring taxonomy in available subtasks

At a high level, the subtasks relevant to paper verification can be grouped roughly as:

1. **Factual alignment within the paper**
   - SciClaimEval-style claim–figure/table alignment (you already mentioned this).
   - Text–equation alignment: checking whether textual statements about equations (e.g. “the gradient is…” or “we can bound X by Y”) actually follow from the displayed formula.
   - Cross-section consistency: e.g., whether the “Methods” description matches the algorithm/pseudocode and the experimental setup.

   Existing benchmarks/tools:
   - Multimodal scientific claim verification (such as SciClaimEval) for table/figure–text factual alignment.  
   - Benchmarks where LLMs are tested on interpreting scientific tables and graphs correctly, and on answering questions about them; these implicitly define error categories like “numeric misread”, “trend misinterpretation”, “unit mismatch”.
   - Benchmarks in the agent-eval / AstaBench ecosystem for “literature understanding” and “DiscoveryBench”-style data/science reasoning, which include tasks like answering questions from papers and reproducing findings; misalignments here correspond to factual or inferential errors in reading. [allenai](https://allenai.org/asta/bench)

2. **Logical/theorem-level correctness**
   - Formal theorem proving of new results claimed in a paper (or at least key lemmas).
   - Proof-checking for provided proofs or sketches (either auto-formalised or manually translated).
   - Consistency checks between assumptions and conclusions.

   Existing subtasks/benchmarks:
   - Autoformalisation + theorem proving benchmarks (Lean, Coq, Isabelle) where models attempt to prove or refute formally stated conjectures.
   - Agentic research benchmarks (e.g., end-to-end discovery in AstaBench) that include reproducing computational proofs or derivations, which can be treated as theorem-verification subtasks. [allenai](https://allenai.org/asta/bench)

3. **Citation correctness and integrity**
   - Citation existence: does a cited work exist and match the metadata?
   - Citation relevance: does the cited work actually support the stated claim (rather than being merely tangential)?
   - Citation fabrication or hallucination in AI-assisted writing.

   Existing subtasks/benchmarks:
   - CiteAudit-style benchmarks that explicitly test detection of hallucinated or falsified citations, and more generally, tools for verifying reference lists and in-text citations for existence and correctness. [arxiv](https://arxiv.org/abs/2602.23452)
   - Observable citation-checking tasks in research-agents frameworks, where agents must validate references against external indexes (CrossRef, Semantic Scholar, etc.). [allenai](https://allenai.org/asta/bench)

4. **Methodology and experimental protocol verification**
   - Reproducibility: can the reported results be reproduced from provided code/data?
   - Configuration correctness: are hyperparameters, splits, and preprocessing consistent with what is described?
   - Detection of data errors (e.g., mislabeled examples, leakage) and evaluation mis-specifications.

   Existing subtasks/benchmarks:
   - Core-Bench-Hard, SUPER-Expert, E2E-Bench in AstaBench, all of which exercise reproduction of computational studies, config reconstruction, and experimental pipeline setup. Misreproduction here corresponds to potential methodological inconsistencies or under-specification in papers. [allenai](https://allenai.org/asta/bench)
   - Benchmarks for detecting data errors in datasets and pipelines (e.g., tools like Raha for configuration-free error detection in tabular data; work on data-error detection and pipeline debugging). [dspace.mit](https://dspace.mit.edu/bitstream/handle/1721.1/137524/raha.pdf?sequence=2)
   - ML reproducibility and leakage studies that systematically catalog where pipelines silently go wrong, which can be turned into error categories for “experimental setup verification”. [pmc.ncbi.nlm.nih](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856/)

5. **Textual factuality and claim verification (external)**
   - Does a claim about prior work, background, or the state of the field match the actual literature?
   - Does a summary or explanation of a known theorem or method accurately reflect the original?

   Existing subtasks/benchmarks:
   - OpenFactCheck-style frameworks for factuality evaluation of LLMs, where claims must be checked against an external corpus. These benchmarks often classify errors into unsupported claims, contradictions, and partially supported claims. [openfactcheck](https://openfactcheck.com/)
   - Literature-review and question-answering benchmarks (LitQA, ScholarQA-CS2, etc.) that judge whether answers correctly cite and summarise scientific literature. Misleading or incorrect answers correspond to paper-level errors like “incorrect background” or “mischaracterization of related work”. [elicit](https://elicit.com/review/e5f458be-e904-40f5-ad7b-03651429b788)

6. **Agent-centric scientific verification tasks**
   - SPOT-like benchmarks where the input is a manuscript with known critical errors and the task is to spot and classify them.
   - Benchmarks (RPC-Bench, PaperAudit-like efforts) where models must identify specific errors (factual, methodological, citation-related) in research text.

   Existing subtasks/benchmarks:
   - SPOT-a Benchmark for AI co-scientists that explicitly collects manuscripts with author-confirmed critical errors (factual, methodological, other) and uses them to evaluate verifiers. The error labels there can be directly imported into your taxonomy. [llms-in-science.github](https://llms-in-science.github.io/spot/)
   - Emerging benchmarks like PaperAudit-Bench and RPC-Bench that aim to categorise and test detection of paper-level errors; these are very close to your main goal and may have their own taxonomies you can align with. [arxiv](https://arxiv.org/html/2601.14289v2)
   - “Research Agora”-style work that defines reusable verification skills (e.g. reference checking, structured writing checks) and benchmarks them; each skill essentially pins down a subtask (and associated error types). [openreview](https://openreview.net/forum?id=svFHXBd2wq)

These families give you a **task-driven skeleton**: each subtask corresponds to a cluster of error types that are empirically grounded and already somewhat operationalised.

***

## 2. Turning subtasks into an incremental taxonomy

Given the above, you can formalise your incremental taxonomy via the following steps.

### Step 1: Define “modules” aligned with subtasks

For each benchmark/tool/subtask, define a module:

- Inputs: what part of the paper it consumes (text sections, figures, tables, code, external literature).
- Outputs: the error labels or verdicts it provides.
- Error semantics: how to interpret its output in the context of paper verification.

Example:

- **SciClaimEval module**  
  - Input: claims referencing figures/tables; associated figure/table data.  
  - Output: supported / contradicted / not verifiable; plus error categories like “numeric mismatch”, “direction/trend mismatch”, “entity mismatch”.  
  - Paper-level mapping: errors here map to “internal factual misalignment between narrative and evidence”.

- **CiteAudit module**  
  - Input: reference list and in-text citations.  
  - Output: hallucinated citations, incorrect metadata, mismatched references, missing DOIs, etc. [arxiv](https://arxiv.org/abs/2602.23452)
  - Paper-level mapping: errors map to “citation integrity violations” (ranging from benign mistakes to severe misrepresentation).

- **SPOT module**  
  - Input: full manuscript.  
  - Output: labelled critical errors (factual, methodological, other) anchored to sections/elements. [openreview](https://openreview.net/pdf/fa9ee7bde83bb14b1f6ca5f27eb3e279ce092d0a.pdf)
  - Paper-level mapping: errors map directly to top-level categories you can adopt or extend.

Your taxonomy then has a **layer** that is literally “Subtasks / Modules”, where each node is an existing benchmark/task.

### Step 2: Define cross-cutting error dimensions

To unify modules, define cross-cutting dimensions:

- **Error locus**: claim-level, figure/table-level, equation-level, dataset-level, pipeline-level, citation-level, background-level.
- **Error type**: factual, logical, methodological, statistical, citation-integrity, reproducibility, misinterpretation, omission/addition/substitution (for content). [aclanthology](https://aclanthology.org/2023.ranlp-1.58/)
- **Severity**: fatal, major, minor, cosmetic.
- **Evidence requirement**: internal (within paper), external (other papers, datasets), computational reproduction (code execution).

For each module, you then:

- Map its native labels to these shared dimensions.
- Mark which dimensions are covered and which are not.

This gives you a **matrix**: rows = modules/benchmarks, columns = shared dimensions, with coverage entries. You’ll likely see that some areas (e.g., theorem correctness) are sparsely covered, while others (citation integrity, data leakage) have richer subtasks.

### Step 3: Make the taxonomy incremental

Incrementality comes from:

- Starting with modules where benchmarks are strong (e.g., SciClaimEval, citation verification, SPOT).
- Adding new modules as new benchmarks/tools appear (e.g., new theorem-proving benchmarks, new data-error detection frameworks).

Concretely:

- Version 0: a taxonomy covering, say, 8–10 modules with good benchmarks (SciClaimEval, CiteAudit, SPOT, Core-Bench-Hard, DiscoveryBench, OpenFactCheck, etc.).
- Version 1+: you incrementally add modules (e.g., autoformalisation tasks, richer data-leakage benchmarks, RPC-Bench, PaperAudit-Bench) and extend cross-cutting dimensions accordingly. [arxiv](https://arxiv.org/html/2601.19916v1)

You explicitly document this “taxonomy as evolving infrastructure”, which fits nicely with the research-agents narrative of evolving skills and benchmarks. [openreview](https://openreview.net/forum?id=svFHXBd2wq)

***

## 3. Connecting subtask results to a unified paper-verification benchmark

Your central research question is:

> Can we generalise the results individually obtained for these subtasks on specialised benchmarks to a more general scientific paper verification benchmark?

Operationally, that means:

1. **Define a composite benchmark** where each paper is annotated with:
   - Ground truth for several modules (e.g., correct/unreliable citations; claims supported/unsupported by figures; presence/absence of critical methodological errors).
   - A unified paper-level label (e.g., “valid main claim”, “invalid main claim”, “requires major revision”).

2. **Train/evaluate an agentic verifier** that:
   - Decomposes the verification task into calls to specialised modules/tools.
   - Aggregates module outputs into a global verdict (using some principled aggregation rule: e.g., learned meta-critic or hand-crafted decision logic).

3. **Analyse transfer and generalisation**:
   - How much does performance on specialised benchmarks predict performance on the composite benchmark?
   - Which subtasks are most predictive of paper-level correctness?
   - Where do interactions or conflicts between modules occur (e.g., citations are fine, but methodology is flawed)?

This directly supports your claim that scientific paper verification is modular and that leveraging existing subtasks yields better verification than monolithic approaches—which is exactly what SPOT and related work start hinting at but don’t fully systematise. [llms-in-science.github](https://llms-in-science.github.io/spot/)

***

## 4. Agentic framework built around “skills” and benchmarks

The agentic framework naturally becomes a “skills marketplace” plus a policy:

- **Skills**: each module/tool is a skill: citation checking, figure-claim checking, theorem proving, code reproduction, data-error detection, external fact-checking, etc.
- **Benchmarks**: each skill has its own benchmark (SciClaimEval, CiteAudit, SPOT, Core-Bench, OpenFactCheck, etc.). Skills are versioned and evaluated on these. [openfactcheck](https://openfactcheck.com/)
- **Policy**: given a paper, the agent decides which skills to apply (and in what sequence), collects their findings, and produces:
  - A structured error report, aligned with your taxonomy.
  - A final verification verdict (e.g., “main claim likely invalid due to X and Y”).

This mirrors recent proposals like the Research Agora: a skills marketplace + benchmarks + test-driven research for verified AI-assisted research. You can cite that conceptual framework as prior art and then argue your work is a concrete instantiation for paper verification. [openreview](https://openreview.net/forum?id=svFHXBd2wq)

***

## 5. Practical steps for your ICLR paper

Putting this into a research plan that fits a paper:

1. **Survey and catalogue subtasks**  
   - Systematically collect tasks/benchmarks/tools that correspond to specific paper-verification subtasks (SciClaimEval, SPOT, CiteAudit, OpenFactCheck, AstaBench components, RPC-Bench, PaperAudit-Bench, theorem-proving benchmarks, data-error detection systems, etc.). [arxiv](https://arxiv.org/html/2601.14289v2)
   - For each, document input format, error definition, metrics, strengths/limitations.

2. **Define the modular taxonomy**  
   - Introduce your subtask/module hierarchy and cross-cutting dimensions.
   - Map each benchmark/tool to taxonomy nodes.
   - Argue why this is more grounded and extensible than pre-defined error taxonomies.

3. **Build a composite verification benchmark**  
   - Extend something SPOT-like (or build your own) where each paper has multiple error annotations, aligned to your modules. [openreview](https://openreview.net/pdf/fa9ee7bde83bb14b1f6ca5f27eb3e279ce092d0a.pdf)
   - Ensure coverage of several modules (at least citation, figure-claim alignment, methodology, external factuality).

4. **Implement a baseline agentic verifier**  
   - Orchestrate existing tools (or approximations) for a subset of modules.
   - Evaluate on your composite benchmark vs monolithic LLM baselines (e.g., “read this paper, spot errors”).

5. **Analyse modular vs monolithic performance**  
   - Show that strong performance on specialised subtasks translates to improved paper-level verification, but also identify where integration is hard (conflicting signals, missing modules).
   - Use ablations: remove skills, measure drop in verification performance.

***


