# Preference Fit

Train a pairwise reward model and evaluate generalization to unseen prompt groups.

## Research question

Can observable answer attributes predict human choices between two responses? Fit a regularized Bradley–Terry model to feature differences. Scale each difference by its root mean square without subtracting the mean, preserving reversal symmetry. Optimize logistic cross entropy with an analytic gradient and use local curvature to describe parameter sensitivity.

## Run an experiment

Use Python 3.11 or 3.12. The example runs locally without API keys or a network connection after installation.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
preference-fit examples/input.json
python -m pytest -q
```

[Input fixture](examples/input.json) · [Example output](examples/report.json) · [Implementation](preferencefit/model.py)

## Data and interpretation

List feature names in vector order. Each comparison gives a prompt group, left and right vectors and a probability target of 1 for a left win, 0 for a right win or 0.5 for a split vote. The positive penalty applies to the sum loss in scaled coordinates. The output uses original feature units.

## Scope

A linear reward cannot express arbitrary interactions or intransitive preferences. The inverse penalized Hessian provides local uncertainty under a Gaussian prior. It does not account for reviewer clustering. The example uses synthetic data. Its results are a check on the implementation and carry no empirical performance claim.

## Validation study

Add prompt-held-out calibration and a comparison reversal check. Fit scaling and weights separately for each held-out prompt. Pool out-of-fold predictions in equal-width calibration bins and verify that swapping alternatives complements the predicted probability. Empty bins are omitted.

See the [analysis](preferencefit/audit.py) and [regression cases](tests/test_audit.py). The command includes these results under `audit`.

## Reproduce the experiment

**Stress test reward learning under a reversed verbosity shortcut**

Draw preference labels from evidence quality alone. During training, verbosity is a near copy of quality. Reverse that correlation at evaluation time without changing the preference mechanism. Compare a model that uses both features with a restricted model that uses only evidence. Report paired log losses across 50 seeded replicates.

```sh
python -m preferencefit.experiment
```

[Experiment code](preferencefit/experiment.py) · [Recorded results](examples/experiment.json) · [Checks](tests/test_experiment.py)
