# Contribution of the PDE correction

The full fixed BRACE-Finance method is compared with the prescribed lift alone
on the same archived independent evaluation states, reference prices and five
positive times (0.01, 0.05, 0.25, 0.5, 1). The lift uses the frozen solver routine
without constructing a basis, fitting coefficients or regenerating prices.
Ten benchmark/dimension combinations are included, each with three independent
seeds. F1–F3 use 31021, 31031, 31041; F4–F5 use 644, 744, 844.
Both the ordinary and narrow-interface grids are retained (60 groups);
the manuscript table uses only ordinary grids. Errors are RMS differences
divided by the RMS reference price. The F4 spread primary cohort also supplies
63 original array-based ablation errors for the expanded median/worst table.

From the Python directory:
```bash
python research/lift_validation/lift_only_audit.py --out runs/lift_validation
python scripts/verify_manuscript.py --out generated/manuscript_audit
```

The four CSV files in results/ are the archived output. Public per-example
copies are in examples/*/results/. The optional --mat-out option exports
the same X, t, reference, uncertainty, full prediction and lift arrays for
the MATLAB archive verification without changing the original Python files.
