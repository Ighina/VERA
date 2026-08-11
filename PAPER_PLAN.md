# Comprehensive Research Plan: Data-Driven Error Detection in Academic Papers

## 1. Overview and Core Contributions
This paper addresses the gap in automated peer review by proposing a data-driven, "in-the-wild" approach to detecting errors in academic papers. Unlike existing datasets that rely on synthetic perturbations (PaperAudit) or extreme retractions across disparate fields (SPOT), this work extracts realistic errors from rejected ICLR 2024 papers using human peer reviews as a signal. 

**Key Contributions:**
1. **Dataset:** A novel dataset of naturally occurring factual/methodological errors in ML papers.
2. **Methodology:** A pipeline for extracting errors using human reviews and comparing them against LLM zero-shot extraction.
3. **Taxonomy:** A bottom-up, domain-specific error taxonomy induced from real data.
4. **Performance Evaluation:** Demonstrating that guiding LLMs with an empirical taxonomy outperforms taxonomy-agnostic approaches and taxonomies imported from synthetic/retraction-based distributions.

---

## 2. Methodology & Dataset Construction

### 2.1. Data Collection
- **Source:** OpenReview (ICLR 2024).
- **Corpus:** Over 800 rejected papers and their corresponding human peer reviews.

### 2.2. Error Extraction & Variance Analysis
- **Reviewer Extraction:** Use an LLM to parse human reviews and extract specific factual/methodological errors claimed by reviewers.
- **LLM "In the Wild" (Taxonomy-Agnostic):** Run an LLM directly on the paper text (without looking at reviews) and ask it to identify errors without providing any predefined taxonomy.
- **Variance Measurement:** Quantify the overlap and difference between (a) inter-reviewer claims, and (b) human-identified vs. LLM-identified errors. This highlights the blind spots of both humans and current LLMs.

### 2.3. Manual Verification
- A subset of extracted errors (from both humans and the LLM) will undergo manual verification to confirm they are objective factual/methodological errors and not subjective disagreements or misunderstandings.

---

## 3. Experimental Design & Cost Optimization

Given the corpus of >800 papers, running top-tier LLMs for multiple extraction, induction, and verification passes can be prohibitively expensive.

### 3.1. Dataset Splitting
- **Training Set (e.g., ~70-80% of papers):** 
  - **Taxonomy Induction:** Use a representative subset of the training set to perform bottom-up clustering of errors to induce the new taxonomy.
  - **Verifier Training:** (Optional) Train/fine-tune a smaller, cost-effective local model (similar to PaperAudit) to classify or verify errors based on the induced taxonomy.
- **Test Set (e.g., ~20-30% of papers):** 
  - Kept strictly hold-out. 
  - This set will be heavily manually verified to serve as the gold-standard ground truth for evaluating the baselines.

### 3.2. Cost Management
- Induce the taxonomy using a random sample of the training set (e.g., 200 papers) rather than the full 600+ training papers, which is sufficient for discovering categorical themes without paying for redundant extraction.
- Use cheaper LLMs (e.g., Claude 3 Haiku or GPT-4o-mini) for the initial parsing of human reviews, reserving expensive models (e.g., Claude 3.5 Sonnet or GPT-4) for direct paper analysis and baseline comparisons on the test set.

---

## 4. Baselines & Evaluation Metrics

To prove the superiority of the induced taxonomy, models will be evaluated on the Test Set under the following prompting conditions:

1. **Baseline 1: Taxonomy-Agnostic (Zero-Shot)** - The LLM is asked to find errors with no guiding categories.
2. **Baseline 2: PaperAudit Taxonomy** - The LLM is guided by the *a priori* / synthetic categories from PaperAudit.
3. **Baseline 3: SPOT Taxonomy** - The LLM is guided by the broad, retraction-based categories from SPOT.
4. **Proposed: Induced Taxonomy** - The LLM is guided by the domain-specific categories derived from the training set.

**Metrics:** Precision, Recall, and F1-Score against the manually verified ground truth in the test set.

---

## 5. Statistical Soundness & Confidence Intervals

*Advice on the proposed folding strategy:*

To maximize statistical soundness while managing costs, you must carefully separate **model/taxonomy stability** from **evaluation confidence**.

1. **Assessing Training Robustness (K-Fold on Train Set):** 
   - *Method:* Split the training set into $k$ folds. Induce a taxonomy or train your small-scale verifier on $k-1$ folds and validate on the remaining fold. 
   - *Purpose:* This proves that your taxonomy induction method is stable (i.e., you get roughly the same categories regardless of which 80% of the training data you use) and helps tune the verifier.
2. **Generating Confidence Intervals (Bootstrapping on Test Set):**
   - *Method:* Once the final taxonomy is induced (using all training data) and the baselines are run on the Test Set, use **bootstrapping** (random sampling with replacement from the test set predictions) to generate 1,000+ simulated test sets. Calculate Precision/Recall/F1 for each.
   - *Purpose:* This provides 95% Confidence Intervals for your metrics. If the lower bound of your Proposed Taxonomy's F1 score is higher than the upper bound of PaperAudit/SPOT's F1 scores, you have statistically significant proof that your taxonomy is better. 
   - *Why this is sound:* Bootstrapping the test results requires zero extra LLM API calls, making it highly cost-effective while providing rigorous statistical bounds.

---

## 6. Target Paper Outline (8 Pages)

1. **Introduction (1.5 pages)**
   - Problem: The gap between synthetic error benchmarks and real-world ML paper flaws.
   - Critique of PaperAudit and SPOT.
   - Proposed Solution & Contributions.
2. **Related Work (1 page)**
   - Automated peer review, synthetic datasets, and error typologies.
3. **Dataset & Taxonomy Induction (2 pages)**
   - ICLR 2024 Scraping & Human Review parsing.
   - LLM "In-the-wild" vs. Human reviewer variance analysis.
   - Bottom-up taxonomy induction and manual verification process.
4. **Experimental Setup (1 page)**
   - Train/Test splits and cost considerations.
   - Baseline definitions (Zero-shot, PaperAudit, SPOT).
5. **Results & Statistical Analysis (1.5 pages)**
   - Performance comparison (Precision, Recall, F1).
   - OOD Analysis: Showing where PaperAudit/SPOT fail on real data.
   - Statistical significance (Confidence intervals via bootstrapping).
6. **Discussion & Limitations (0.75 pages)**
   - Generalizability to other domains, inherent noise in reviews.
7. **Conclusion (0.25 pages)**