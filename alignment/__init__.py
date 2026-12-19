"""Finite-action preference optimization with an exact utility oracle."""

from .core import Comparisons, Fit, fit, log_policy, value
from .diagnostics import assess, support

__all__ = ["Comparisons", "Fit", "assess", "fit", "log_policy", "support", "value"]
