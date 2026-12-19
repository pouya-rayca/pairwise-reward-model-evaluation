# Can calibration error triple without changing any prediction?

[Project overview](README.md) · [Baseline report](examples/report.json) · [Method notes](docs/methods.md) · [Model tests](tests/test_model.py)

## Change the reporting rule

The [fixture](examples/input.json) contains twelve comparisons across six prompt groups. For each held-out prompt the estimator refits on the other groups. It then pools the left-win probabilities and bins them on a uniform grid.

| Requested bins | Occupied bins | Expected calibration error | Held-out log loss |
|---:|---:|---:|---:|
| 1 | 1 | 0.1157 | 0.5744 |
| 3 | 3 | 0.1626 | 0.5744 |
| 5 | 4 | 0.3177 | 0.5744 |
| 10 | 5 | 0.3177 | 0.5744 |
| 20 | 6 | 0.3177 | 0.5744 |

A single bin compares the average predicted probability with the overall fraction of left wins. Opposite errors can cancel inside it. Finer bins can expose that cancellation, but sparse bins also amplify sampling noise. The plateau here does not establish that five bins are generally sufficient.

## Reproduce the comparison

After [installing the project](README.md#run-the-study), run this block from the repository root. It works on copies of the synthetic fixture and leaves the original files unchanged.

```sh
python - <<'PYTHON'
import json
from copy import deepcopy
from pathlib import Path
from preferencefit.model import analyze
from preferencefit.audit import audit

data = json.loads(Path("examples/input.json").read_text())
for bins in (1, 3, 5, 10, 20):
    d = deepcopy(data)
    d["bins"] = bins
    check = audit(d, analyze(d))
    print(bins, len(check["calibration"]), check["ece"],
          check["held_out"]["log_loss"], check["reversal_error"])
PYTHON
```

## Audit before ranking models

Use `audit.probability_left` for held-out probabilities. The top-level probabilities in the [example report](examples/report.json) come from the full training fit. The report uses four bins, giving an ECE of 0.207. Empty bins are omitted. Retain the bin counts alongside the estimated frequencies.

The reversal error stays near machine precision because the score uses differences of alternative features. This catches failures of antisymmetry. It does not show that preferences are free of ordering bias.

For the [shortcut reversal experiment](examples/experiment.json), the full model’s mean log loss rises from 0.468 to 0.691 under reversal. The quality-only comparator stays near 0.473. That shift changes the evaluation population itself. Rebinning the original probabilities cannot recover this information.

## Trace the calculation

[Model](preferencefit/model.py) · [Audit](preferencefit/audit.py) · [Audit tests](tests/test_audit.py) · [Controlled experiment](preferencefit/experiment.py)

## Related experiment

[Direct preference optimization under label noise](alignment/README.md)

In the tabular preference study, knowing that 25% of comparisons were flipped reduced mean regret from 0.262 to 0.106 with full comparison support. Disconnecting the comparison graph removed the clear benefit. The experiment exposes the role of the reference policy and tests against an exact oracle.
