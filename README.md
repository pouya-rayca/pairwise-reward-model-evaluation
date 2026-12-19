# Testing pairwise reward models under a change in reviewer shortcuts

[![Tracked source bytes by language, including tests](docs/source-bytes.svg)](#implementation-map)

A longer answer can appear more convincing when higher-quality answers happen to be longer in training. The controlled experiment reverses that association while preserving the rule that generates each preference.

Train a pairwise reward model and evaluate generalization to unseen prompt groups. The package runs as a Python command or as a local experiment service. The included study uses synthetic examples.

```mermaid
flowchart LR
    A["Grouped comparisons"]
    B["Difference features"]
    C["Regularized likelihood"]
    D["Unseen prompt predictions"]
    E["Shortcut reversal"]
    A --> B --> C --> D --> E
```

## Additional analysis

**[Local posterior uncertainty for pairwise rewards](docs/advanced-engine.md)**

The [Go estimator](engines/main.go) adds a second fitting path based on damped Newton updates. It reports uncertainty in the latent reward difference for each comparison, integrates the win probability over that uncertainty and estimates how many parameter directions the observations constrain.

```sh
go run ./engines < examples/input.json
```

[Go implementation](engines/main.go) · [Test cases](engines/main_test.go) · [Example result](engines/result.json)

## Implementation map

The chart counts bytes in tracked source and test files by extension. It excludes data, documentation, lockfiles and workflow configuration. Rebuild it from the repository root with `python scripts/source_bytes.py` after staging new files. GitHub Linguist uses its own classification rules.

| Language | Module | Responsibility |
| --- | --- | --- |
| Python | [Model](preferencefit/model.py) · [FastAPI](preferencefit/service.py) | Research computation and experiment API |
| Go | [Batch client](cmd/batch/batch.go) | Concurrent submissions with ordered receipts |
| Rust | [Independent calculation](native/check.rs) | Recompute selected measurements from tabular observations |
| Java | [Comparison utility](native/Compare.java) | Validate keys and numerical tolerances |
| SQL | [SQLite schema](preferencefit/schema.sql) | Transactional storage and windowed comparisons |
| Shell | [Verification script](scripts/check.sh) | Build and run the cross-language checks |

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
