# Experiment 01 — regularized logistic regression (from scratch, L2)
## Measured (Social_Network_Ads, lr = 0.01, lambda = 1)
Test accuracy by iteration count:

| Iterations | Train acc | Test acc |
|-----------|-----------|----------|
| 1         | 0.3594    | 0.7375   |
| 10        | 0.7844    | 0.7375   |
| 100       | 0.7438    | 0.7125   |
| 1000+     | 0.6406    | 0.6500   |

After ~100 iterations the accuracy degrades. Compare with the unregularized
version, which stays at 0.7875 train / 0.7375 test.

Likely cause (from reading `models/regularized_logistic_regression/variants/reg_log.py`):
the penalty is added to the gradient as `lambda * theta` rather than the usual
`(lambda / n) * theta`, so with lambda = 1 the regularization is very strong and
keeps shrinking the slope weight towards zero as training goes on. The
long-run accuracies (0.6406 train / 0.6500 test) look like what a model that
predicts only the majority class would score. This has not been re-run with a
fix yet.
================================================================
