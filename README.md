# Testing pairwise reward models under a change in reviewer shortcuts

A longer answer can appear more convincing when higher-quality answers happen to be longer in training. The controlled experiment reverses that association while preserving the rule that generates each preference.

[Replicate the comparison](RESEARCH.md) · [Run locally](#run-the-study) · [Methods](docs/methods.md) · [Verification](docs/verification.md) · [Service guide](docs/operations.md)

## Can calibration error triple without changing any prediction?

On twelve held-out comparisons, expected calibration error rises from **0.116 to 0.318** when the bin count changes. The fitted probabilities and log loss stay fixed. [See the sensitivity analysis →](RESEARCH.md)

## Can correcting noisy labels recover a good policy?

In the tabular preference study, knowing that 25% of comparisons were flipped reduced mean regret from 0.262 to 0.106 with full comparison support. Disconnecting the comparison graph removed the clear benefit. The experiment exposes the role of the reference policy and tests against an exact oracle.

[Direct preference optimization under label noise](alignment/README.md) · [Study implementation](alignment/)

```mermaid
flowchart LR
    A["Grouped comparisons"]
    B["Difference features"]
    C["Regularized likelihood"]
    D["Unseen prompt predictions"]
    E["Shortcut reversal"]
    A --> B --> C --> D --> E
```

## Run the study

Use Python 3.11 or 3.12 from the repository root.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test,service]'
preference-fit examples/input.json
python -m preferencefit.experiment
python -m pytest -q
```

The first command after installation reads [this input](examples/input.json) and writes a JSON report to standard output. The second runs the [controlled study](preferencefit/experiment.py). Compare your output with the [reference report](examples/report.json) and [recorded experiment](examples/experiment.json). Minor floating-point differences can occur across numerical libraries.

## What to look for

Reversing a spurious link between length and quality raised the full model’s average log loss from 0.468 to 0.691. The quality-only model stayed near 0.47.

Inspect the training loss and held-out reliability bins separately. The held-out group cannot contribute to scaling. The experiment then tests a stronger shift by changing the relation between verbosity and evidence. A stable in-distribution score alone would miss this failure.

## [Local posterior uncertainty for pairwise rewards](docs/advanced-engine.md)

The [Go estimator](engines/main.go) adds a second fitting path based on damped Newton updates. It reports uncertainty in the latent reward difference for each comparison, integrates the win probability over that uncertainty and estimates how many parameter directions the observations constrain.

```sh
go run ./engines < examples/input.json
```

[Go implementation](engines/main.go) · [Test cases](engines/main_test.go) · [Example result](engines/result.json)

## Read the implementation

| Question | Start here |
| --- | --- |
| Which assumptions drive the result? | [Derivation, worked example and failure modes](docs/methods.md) |
| What does the estimator actually compute? | [Core implementation](preferencefit/model.py) and [audit](preferencefit/audit.py) |
| Which checks are independent? | [Verification protocol](docs/verification.md) and [Rust computation](native/check.rs) |
| How are runs stored and compared? | [Architecture and transaction model](docs/architecture.md) |
| How do I replay a batch? | [Operator guide](docs/operations.md) |
| How do I challenge the assumptions? | [Tests](tests) and [experiment design](docs/experiment.md) |

## Scope and provenance

A linear reward cannot express arbitrary interactions or intransitive preferences. The inverse penalized Hessian provides local uncertainty under a Gaussian prior. It does not account for reviewer clustering. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

This research prototype includes AI-assisted code and documentation. The model, audit, experiment and Rust calculation are specific to this project. The local run service, Go client and Java comparison utility follow a shared implementation across the portfolio so each repository can run independently.
