# Experimental protocol

**Stress test reward learning under a reversed verbosity shortcut**

Draw preference labels from evidence quality alone. During training, verbosity is a near copy of quality. Reverse that correlation at evaluation time without changing the preference mechanism. Compare a model that uses both features with a restricted model that uses only evidence. Report paired log losses across 50 seeded replicates.

## Reproduction

```sh
python -m preferencefit.experiment > reproduced.json
python -m pytest -q tests/test_experiment.py tests/test_audit.py
```

Run these commands from the repository root. The study constructs its own cases in [experiment.py](../preferencefit/experiment.py). Editing the CLI example changes a separate run. Keep both inputs when reporting a discrepancy.

## Recorded observation

Reversing a spurious link between length and quality raised the full model’s average log loss from 0.468 to 0.691. The quality-only model stayed near 0.47.

[Inspect the recorded values](../examples/experiment.json). The numbers describe one scripted experiment. Signal strength, sampling scheme and input distribution constrain any extrapolation.

## A falsification exercise

Swap both alternatives and complement every label. The recovered weights should be unchanged within optimization tolerance. Then compare a single prediction before and after the swap.

Keep the original file unchanged and write the altered data to `alternative.json`. Run the following comparison before inspecting any aggregate metric.

```sh
preference-fit examples/input.json > baseline.json
preference-fit alternative.json > alternative-report.json
diff -u baseline.json alternative-report.json
```

A nonzero diff exit status is expected when the output changes. Check which fields moved, whether the change propagated to the audit and whether it is consistent with the mechanism above.

## What to record in a replication

Include the exact Git revision, input, Python version, dependencies, random seed where applicable and both reports. Describe any excluded cases, changed denominators or unavailable metrics. Record a null result as carefully as a positive one.

Inspect the training loss and held-out reliability bins separately. The held-out group cannot contribute to scaling. The experiment then tests a stronger shift by changing the relation between verbosity and evidence. A stable in-distribution score alone would miss this failure.
