# Local posterior uncertainty for pairwise rewards

The [Go estimator](../engines/main.go) adds a second fitting path based on damped Newton updates. It reports uncertainty in the latent reward difference for each comparison, integrates the win probability over that uncertainty and estimates how many parameter directions the observations constrain.

```sh
go run ./engines -iterations 100 < examples/input.json
go test ./engines
```

The first synthetic pair has a fitted logit near 1.13 and a local standard deviation near 0.68. Its posterior mean win probability is about 0.737, with a broad interval of 0.449 to 0.922. The interval quantifies uncertainty in a probability under the assumed model. It cannot describe the range of a single binary vote.

## Numerical path

```mermaid
flowchart LR
    A[Pair differences] --> B[RMS scaling]
    B --> C[Gradient and curvature]
    C --> D[Cholesky solve]
    D --> E[Backtracking]
    E -->|Repeat| C
    E -->|Converged| F[Local Gaussian approximation]
    F --> G[Logistic normal quadrature]
```

The objective is summed logistic loss plus half the penalty times squared coefficient norm. The positive penalty corresponds to an isotropic Gaussian prior in scaled coordinates. The Hessian combines weighted outer products of difference vectors with the prior precision. A lower triangular Cholesky factor permits direct solves without storing an explicit inverse.

A proposed update is accepted when the objective decreases by at least 0.0001 times the step length times the Newton decrement squared. Otherwise the line search halves the step. The trace records each accepted objective. A singular factorization, exhausted iteration budget or stalled line search produces an error.

For a comparison vector x, solve Lz = x. The latent variance under the local Gaussian model is zᵀz. A symmetric 512-point midpoint grid on [−8, 8] standard deviations estimates the logistic-normal mean. The effective dimension is the number of features minus the penalty times the trace of the inverse Hessian in scaled coordinates. A feature that is always zero retains its prior variance and contributes zero effective dimensions.

## Validation boundaries

The calculations are in-sample, conditional on the supplied comparisons and prior strength. The local Gaussian approximation can be poor for sparse or separated data. The fixed grid can be inaccurate for extremely large latent variance. Use the Python prompt-held-out analysis for predictive generalization.

The estimator supports up to 256 features. Dense curvature accumulation costs O(np²) for n comparisons and p features. Cholesky factorization costs O(p³). Tests compare derivatives with finite differences, verify a known linear solution and check reversal symmetry.
