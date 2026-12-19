# Testing pairwise reward models under a change in reviewer shortcuts

Can observable answer attributes predict human choices between two responses? Fit a regularized Bradley–Terry model to feature differences. Scale each difference by its root mean square without subtracting the mean, preserving reversal symmetry. Optimize logistic cross entropy with an analytic gradient and use local curvature to describe parameter sensitivity.

## Mathematical model

$$
\nabla L(w)=X^\top(\sigma(Xw)-y)+\lambda w
$$

Swapping the left and right answers negates the feature vector. The predicted left-win probability must become one minus its original value. An arbitrary intercept or subtraction of the sample mean would generally break this identity. Root mean square scaling retains it.

## Input contract

List feature names in vector order. Each comparison gives a prompt group, left and right vectors and a probability target of 1 for a left win, 0 for a right win or 0.5 for a split vote. The positive penalty applies to the sum loss in scaled coordinates. The output uses original feature units.

Read the [complete JSON fixture](../examples/input.json) alongside the [input handling code](../preferencefit/model.py). Keep the fixture order when comparing the saved output. If a data transformation changes units, document the conversion before fitting or replaying the model.

## Why this validation design

Fit scaling and weights separately for each held-out prompt. Pool out-of-fold predictions in equal-width calibration bins and verify that swapping alternatives complements the predicted probability. Empty bins are omitted.

Inspect the training loss and held-out reliability bins separately. The held-out group cannot contribute to scaling. The experiment then tests a stronger shift by changing the relation between verbosity and evidence. A stable in-distribution score alone would miss this failure.

## Cost and failure modes

Each prompt group triggers a fresh optimization. The curvature matrix scales quadratically in feature dimension. Votes with target 0.5 contribute to fitting and Brier loss but are excluded from decisive-choice accuracy.

A linear reward cannot express arbitrary interactions or intransitive preferences. The inverse penalized Hessian provides local uncertainty under a Gaussian prior. It does not account for reviewer clustering. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

[Study protocol](experiment.md) · [Cross-language verification](verification.md)
