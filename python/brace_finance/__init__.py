"""Public, paper-numbered entry point to the frozen BRACE-Finance solver."""
from pathlib import Path
import importlib
import sys

ROOT = Path(__file__).resolve().parents[1]
PAPER_TO_LEGACY = {"F1": "F1", "F2": "F2", "F3": "F3", "F4": "F5", "F5": "F4"}
LEGACY_TO_PAPER = {v: k for k, v in PAPER_TO_LEGACY.items()}
CONTRACTS = {
    "F1": ("Single-asset European call", 1.0, (1,)),
    "F2": ("Geometric basket call", 1.0, (8, 100)),
    "F3": ("Arithmetic basket call", 1.0, (8, 100, 500)),
    "F4": ("Signed spread call", 0.10, (8, 50, 100)),
    "F5": ("Maximum call", 1.35, (8,)),
}

def legacy_modules():
    """Load original module names, keeping archival identifiers unchanged."""
    for path in (ROOT / "research" / "legacy", ROOT / "research" / "comparisons"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

def make_model(case, dimension):
    """Create the original frozen model using the current paper identifier.

    The returned original Model has an archival .case attribute; its payoff,
    drift, volatility and covariance are exactly those in the study.
    """
    if case not in CONTRACTS or dimension not in CONTRACTS[case][2]:
        raise ValueError(f"Choose a paper case/dimension from {CONTRACTS}")
    legacy_modules()
    return importlib.import_module("models").Model(PAPER_TO_LEGACY[case], dimension)

def fit(case, dimension, seed=644, design="fixed"):
    """Fit the frozen rank-adapted, degree-six slabwise PDE surface.

    Returns (predict, spatial_rank); predict accepts log-normalized prices x
    of shape (n, d) and an array of times to maturity, returning (n, nt).
    No reference-price data are used in fitting. See README for cost caveats.
    """
    if design not in ("fixed", "transport"):
        raise ValueError("design must be fixed or transport")
    model = make_model(case, dimension)
    from experiment22 import brace_fit
    return brace_fit(model, seed, design)
