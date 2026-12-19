# Learning from preferences when the shortcut stops working

Two reward models see the same training comparisons. One scores the quality of the evidence. The other can also use answer length. On familiar examples the second model has slightly better log loss. Then the relationship between quality and length reverses. The rule that decides the winner stays fixed.

**The model with both features goes from 0.468 to 0.691 mean log loss. The quality-only model stays near 0.47.**

That reversal opens a wider question about preference learning. What can we infer from the comparisons we have, and which conclusions depend on assumptions we supplied ourselves? This project traces the problem from a single pair of answers through prompt-held-out calibration and into a policy optimized against a reference distribution.

[Reproduce the experiments](#run-the-study) · [Inspect a pair](#the-first-comparison) · [Audit calibration](#twelve-predictions-five-ways-to-report-them) · [Check policy support](#the-comparisons-you-never-collected) · [Test the implementation](#engineering-checks)

## The controlled reversal

The [experiment](preferencefit/experiment.py) uses a latent quality difference drawn from a standard normal distribution. A left win has probability sigmoid(2 × quality). The length difference tracks quality with independent Gaussian noise of standard deviation 0.08 during training. In the shifted population it tracks negative quality with the same noise level.

```mermaid
flowchart TD
    Q["Quality difference"] --> P["Probability of a left win"]
    P --> V["Sampled vote"]
    Q --> L["Length during training"]
    Q --> R["Length after reversal"]
    N["Small independent noise"] --> L
    M["Small independent noise"] --> R
    L --> F["Fit quality and length"]
    Q --> F
    V --> F
    F --> T["Freeze coefficients"]
    T --> S["Score shifted pairs"]
    R --> S
    Q --> S
```

Each of 50 repetitions draws 120 training pairs. The two fits share those examples and use the same penalty of three. Both then predict the same 500 fresh comparisons per condition. This pairing makes the difference within each repetition especially useful.

| Evaluation population | Quality and length | Quality alone |
|---|---:|---:|
| Original association | 0.4685 | 0.4726 |
| Reversed association | 0.6907 | 0.4737 |

The median increase in log loss relative to the quality-only fit in the reversed population was 0.218. The empirical fifth and 95th percentiles were 0.157 and 0.274. Those numbers describe variation across the generated experiments. See [the recorded run](examples/experiment.json) and [experiment design](docs/experiment.md).

When two features nearly duplicate each other, many coefficient combinations produce similar predictions on the training data. A quadratic penalty can favor sharing weight between them. Once the second feature changes direction, the two contributions can cancel. A constant probability of one half has log loss about 0.693, close to the observed shifted result.

This construction gives us a known causal rule for the synthetic votes. A real annotation process might genuinely reward length or concision. The experiment alone cannot tell you which feature to remove from a real model.

## Run the study

Use Python 3.11 or 3.12 from the repository root. The first command after installation fits the small three-feature fixture. The second runs the separate two-feature reversal above. The final two analysis commands fit and stress-test a tabular preference policy.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
preference-fit examples/input.json > pairs.json
python -m preferencefit.experiment > reversal.json
python -m alignment fit alignment/example.json > policy.json
python -m alignment study --seed 715 --repeats 24 > support.json
python -m pytest -q
```

Compare `pairs.json` with [the example fit](examples/report.json) and `support.json` with [the reported policy study](alignment/README.md). The fixture uses explicit feature vectors. Training or downloading a language model is unnecessary.

## The first comparison

The first pair in [the input file](examples/input.json) belongs to prompt `q0`. Its left answer wins. The feature names establish column order for every comparison.

| Feature | Left | Right | Difference | Full-fit coefficient | Contribution |
|---|---:|---:|---:|---:|---:|
| Evidence | 2 | 1 | +1 | +0.2169 | +0.2169 |
| Verbosity | 3 | 4 | −1 | −0.0312 | +0.0312 |
| Tool failures | 0 | 1 | −1 | −0.8847 | +0.8847 |

The difference vector times the coefficients gives a logit of approximately 1.1329. Applying the logistic function gives a left-win probability of **0.7564**. Most of the logit comes from the right answer’s additional tool failure. The contribution calculation describes this fitted example. It cannot establish that fixing a tool failure would change the reviewer’s decision by that amount.

Swapping the answers negates every difference. The logit changes sign and the probabilities sum to one. The largest numerical deviation from this identity in the [held-out audit](preferencefit/audit.py) is roughly 1.1 × 10⁻¹⁶. An actual reviewer could still prefer whichever answer appears first. Testing that hypothesis requires randomized answer order or evidence from the annotation process.

### What gets optimized

The [Python model](preferencefit/model.py) divides each difference column by its root mean square in the training subset. A column of zeros gets scale one. Optimization starts at zero and uses L-BFGS-B with an analytic gradient. For each scaled row the loss is the softplus of the logit minus the label times that logit. A quadratic penalty on the scaled coefficients completes the objective.

The model accepts left wins, right wins and ties encoded as 1, 0 and 0.5. Ties contribute fractional targets to the likelihood and Brier score. Accuracy excludes tied labels and assigns half credit to an exact zero logit on a decisive pair. The example contains one tie, leaving eleven comparisons in the accuracy denominator.

## Twelve predictions, five ways to report them

The training fit sees all twelve examples. Predicting an unfamiliar prompt calls for a different calculation. Remove both rows for one prompt, recompute the scales and coefficients on the other five prompts, then score the two rows that were held back. Repeat until each row has a prediction.

```mermaid
sequenceDiagram
    participant D as Comparison table
    participant F as Training fold
    participant H as Held out rows
    participant A as Audit
    loop Each of six prompts
        D->>F: Other five prompts
        D->>H: Two comparisons
        F->>F: Compute RMS scales and optimize
        F->>H: Coefficients in original units
        H->>A: Original and swapped probabilities
    end
    A->>A: Pool predictions and group into bins
```

The first pair’s held-out probability is 0.7310. The value 0.7564 calculated earlier comes from the full training fit. Keep `audit.probability_left` separate from the top-level `probability_left` when exporting results. Here accuracy stays at 10/11 while log loss rises from 0.4759 to 0.5744 and Brier score rises from 0.1256 to 0.1483.

The default fixture requests four equal-width probability bins. The lowest is empty. The next contains six comparisons with mean predicted probability 0.3616 and observed mean label 0.0833. This bin contributes approximately (6 / 12) × |0.3616 − 0.0833| = 0.1392 to an overall expected calibration error of 0.2065.

The [rebinning experiment](RESEARCH.md) keeps the predictions fixed and changes only the reporting grid.

| Requested bins | Occupied bins | Expected calibration error | Held-out log loss |
|---:|---:|---:|---:|
| 1 | 1 | 0.1157 | 0.5744 |
| 3 | 3 | 0.1626 | 0.5744 |
| 5 | 4 | 0.3177 | 0.5744 |
| 10 | 5 | 0.3177 | 0.5744 |
| 20 | 6 | 0.3177 | 0.5744 |

A coarse grid allows opposite errors to cancel. A fine grid gives a few noisy observations an outsized role in estimating each bin’s frequency. State the binning rule alongside its counts. The plateau at five bins is a property of these twelve predictions.

## How uncertain is the first logit?

With Go 1.22 or later, run a second fit and inspect the [recorded diagnostics](engines/result.json).

```sh
go run ./engines -iterations 100 < examples/input.json
go test ./engines
```

The [Go estimator](engines/main.go) implements damped Newton steps. It factors the penalized curvature matrix and solves for a candidate update. A line search shortens the step until the objective decreases sufficiently. The recorded objective falls from 8.3178 to 6.2521.

```mermaid
flowchart TB
    A["Current coefficients"] --> B["Gradient and curvature"]
    B --> C["Cholesky solve"]
    C --> D{"Enough decrease?"}
    D -->|No| E["Halve step"]
    E --> D
    D -->|Yes| F["Accept update"]
    F --> G{"Converged?"}
    G -->|No| A
    G -->|Yes| H["Local Gaussian model"]
    H --> I["Integrate win probability"]
```

For the first comparison, local logit standard deviation is 0.6832. Integrating the sigmoid against this Gaussian approximation gives a mean probability of 0.7370 and an interval from 0.4486 to 0.9221. This is a third quantity, distinct from both the plug-in probability and the prediction obtained by withholding prompt `q0`.

The effective dimension is about 1.37 for three features under this penalty. The [curvature notes](docs/advanced-engine.md) explain the prior and integration grid. The approximation conditions on the fitted comparisons. Reviewer clustering, model misspecification and changes in the annotation population need separate analysis.

## The comparisons you never collected

![With a complete graph, correction cuts regret from 0.2618 to 0.1058. With disconnected support, regret rises slightly.](figures/support-regret.svg)

The [alignment study](alignment/README.md) replaces the shared feature model with an independent score for each candidate answer within each prompt. The example has four candidates per prompt. Each edge below means that the dataset contains at least one comparison of those answers.

```mermaid
flowchart TB
    subgraph Connected
        A0["Answer 0"] --- A1["Answer 1"]
        A1 --- A2["Answer 2"]
        A2 --- A3["Answer 3"]
    end
    subgraph Disconnected
        B0["Answer 0"] --- B1["Answer 1"]
        B2["Answer 2"] --- B3["Answer 3"]
    end
```

The [second prompt](alignment/example.json) has 18 left wins from 30 comparisons of answers zero and one, and 22 from 30 comparisons of answers two and three. Adding five to both scores in the second pair leaves every observed preference probability unchanged. Yet the resulting policy can move almost all its mass into that pair. The regularization penalty picks an offset even when the comparisons supply no evidence for it.

The [optimizer](alignment/core.py) multiplies the reference probability by the exponential of each score divided by β, then normalizes within a prompt. In the example the fitted policy assigns 55.2% probability to answer two of the second prompt, despite its negative synthetic reward. Rewards are withheld from fitting and used by [the oracle](alignment/diagnostics.py) to measure the cost of the allocation.

### An independent check on regret

For known synthetic rewards the oracle policy uses those rewards in place of fitted scores. Subtract the learned policy’s regularized utility from the oracle utility. The example gives 0.5242 − 0.1395 = 0.3847. The same regret equals β times the KL divergence from the learned policy to the oracle policy. The implementation computes both quantities and checks agreement. Getting the direction of that divergence wrong would break the check even if every pairwise prediction were correct.

An additional check changes every reward on a prompt by the same constant. This moves the absolute utility of both policies equally. Their probability vectors and regret must remain unchanged. The [alignment tests](alignment/tests/test_alignment.py) exercise this symmetry alongside numerical gradients and an analytically solvable pair.

### Spend the same budget differently

The [stress study](alignment/study.py) spends 300 labels per prompt across six answers. The bridge design moves six labels from within-group comparisons to one cross-group pair. Complete coverage allocates twenty labels to each of fifteen pairs. Values below are mean regret across 24 synthetic worlds at β = 0.8. Lower is better.

| Comparison design | Clean labels | 25% flipped | Known flip rate correction |
|---|---:|---:|---:|
| Disconnected | 0.6378 | 0.6839 | 0.6912 |
| Single bridge | 0.0603 | 0.3480 | 0.3108 |
| Complete | 0.0215 | 0.2618 | 0.1058 |

With complete coverage, correction improves expected pair accuracy only from 0.7831 to 0.7865 while reducing regret by 0.1560. The disconnected case shows no clear benefit. This experiment deliberately gives unobserved contrasts substantial value and supplies the true symmetric flip rate. Real reviewer disagreements can follow a different process.

## Engineering checks

- **Questionable coefficients.** Inspect column order, constant differences and penalty strength. [Model tests](tests/test_model.py) check analytic gradients against finite differences and exercise ties and unused features.
- **Missing audit metrics.** Supply at least two prompt groups. Inspect [the audit tests](tests/test_audit.py) and compare training and held-out arrays separately.
- **Unexpected policy mass.** Check `support.components` before changing the optimizer. The [alignment tests](alignment/tests/test_alignment.py) exercise the policy calculation independently of the feature model.
- **Numerical discrepancies.** With Rust, Go and Java available, run `bash scripts/check.sh`. [Rust](native/check.rs) recomputes training log loss and Brier score from exported logits and labels. [Go tests](engines/main_test.go) cover the separate curvature path.
- **Replaying a series.** Use the [operator guide](docs/operations.md) and [storage architecture](docs/architecture.md) to retrieve the exact input associated with a run ID.

See [the methods](docs/methods.md), [verification protocol](docs/verification.md) and [full test suite](tests) for additional checks.

## Scope and provenance

A linear score cannot represent arbitrary interactions or intransitive preferences. The tabular policy study evaluates the same prompts used for training. Its results cannot establish transfer to new prompts. All examples use synthetic data.

This research prototype includes AI-assisted code and documentation. The model, audit, experiments and Rust calculation are specific to this project. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
