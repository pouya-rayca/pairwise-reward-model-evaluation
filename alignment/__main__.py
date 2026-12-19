"""Train on aggregate preference counts or reproduce the support study."""

import argparse
import json
from pathlib import Path

from .core import Comparisons, fit
from .diagnostics import assess, support
from .study import study


def train(payload):
    if not isinstance(payload, dict) or set(payload) - {
        "reference",
        "counts",
        "rewards",
        "beta",
        "flip_rate",
        "penalty",
    }:
        raise ValueError("expected an object containing known training fields")
    data = Comparisons(payload["reference"], payload["counts"])
    beta = payload.get("beta", 1.0)
    model = fit(
        data,
        beta,
        flip_rate=payload.get("flip_rate", 0.0),
        penalty=payload.get("penalty", 0.1),
    )
    output = {**model.as_dict(), "support": support(data)}
    if "rewards" in payload:
        output["evaluation"] = assess(data, payload["rewards"], model.scores, beta)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit", help="fit from JSON counts")
    training.add_argument("input", type=Path)
    experiment = commands.add_parser("study", help="stress test policy regret")
    experiment.add_argument("--repeats", type=int, default=24)
    experiment.add_argument("--seed", type=int, default=715)
    experiment.add_argument("--beta", type=float, default=0.8)
    experiment.add_argument("--penalty", type=float, default=0.1)
    args = parser.parse_args(argv)
    try:
        if args.command == "fit":
            output = train(json.loads(args.input.read_text(encoding="utf-8")))
        else:
            output = study(args.repeats, args.seed, args.beta, args.penalty)
        print(json.dumps(output, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, KeyError, ArithmeticError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
