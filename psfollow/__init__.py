"""PS-Follow (Position and Shape Following): who follows whom in a pair of time series, with what delay, and in which sense.
The user sets one value, the maximum delay delta. See README.md and examples/quickstart.py."""
from .core import analyze, population_gate, report_windows, default_params, coordinate_signs, coarsen, RELATIONS, SIGMA
from .datasets import load_baboons

__version__ = "0.2.0"
