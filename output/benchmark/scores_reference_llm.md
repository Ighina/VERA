# Guided error detection on the held-out test set

- Test papers: **257**; targets: 1180 (mined reviewer reference)
- Matcher: `llm`; 1000 cluster-bootstrap draws over papers, 95% CIs

> Scored against the **reviewer reference**, which is weak: reviewers miss errors and are sometimes wrong. `recall` is coverage of what reviewers reported, and unmatched findings are `novel`, not false positives. Precision and F1 require the manually verified test set.

## Arms

| Arm | Findings | recall | novel rate |
| --- | ---: | ---: | ---: |
| `zeroshot` | 3424 | 0.066 [0.051, 0.081] | 0.977 [0.972, 0.983] |

*the proposed arm 'induced' is not among the arms run (['zeroshot']); no paired comparison was made*
