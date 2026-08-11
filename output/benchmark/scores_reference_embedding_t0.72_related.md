# Guided error detection on the held-out test set

- Test papers: **257**; targets: 1180 (mined reviewer reference)
- Matcher: `embedding`; 1000 cluster-bootstrap draws over papers, 95% CIs

> Scored against the **reviewer reference**, which is weak: reviewers miss errors and are sometimes wrong. `recall` is coverage of what reviewers reported, and unmatched findings are `novel`, not false positives. Precision and F1 require the manually verified test set.

## Arms

| Arm | Findings | recall | novel rate |
| --- | ---: | ---: | ---: |
| `zeroshot` | 3424 | 0.156 [0.134, 0.179] | 0.946 [0.937, 0.955] |

*the proposed arm 'induced' is not among the arms run (['zeroshot']); no paired comparison was made*

## Per arm and model

| Arm \| model | recall | novel_rate |
| --- | ---: | ---: |
| `zeroshot|claude/claude-sonnet-5` | 0.075 | 0.936 |
| `zeroshot|deepseek/deepseek-v4-pro` | 0.075 | 0.894 |
| `zeroshot|openai/gpt-5.6-luna` | 0.064 | 0.938 |
