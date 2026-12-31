# BRACE-Finance numerical analysis update

Integrated extension of the BRACE-Finance manuscript-aligned GitHub package. Keep the five original contracts and solver architecture unchanged. This folder supersedes the previous separate 500D validation add-on by including the completed original-driver 500D references and records, agreement testing against the reused-draw reference, a fresh serial scaling study, and a fixed-space temporal diagnostic.

## Serial dimension scaling (F3)
The original fixed sequential recovery is repeated for d = 8, 100, 500, at each seed 31021, 31031, 31041, using a single BLAS thread, no concurrent numerical jobs, rotated dimension ordering, and a 64-state ordinary price-query batch at the same nine times for all runs. The 8D query is the first 64 of the archived 128 states; the others use their original 64 states. Setup includes the frozen construction, operator actions, basis compression, numerical forcing, factorization and coefficient recovery; online evaluation computes the lift and trial functions and the price trajectory (operator values are also evaluated by the same routine). Reference generation, diagnostics and replay checks are excluded from both timed operations. Grouped coefficient tensor caches are cleared per fit. Timings apply to this implementation/host, not a cross-method cost superiority claim. Historical numerical accuracy statistics still use the original validation evaluation sets.

Reproduce (from this update folder):
```bash
python serial_dimension_scaling.py /path/to/BRACE-Finance validation500 --out new_scaling
```
See results/scaling_records.csv, results/scaling_summary.csv, results/environment.json and run.log. All nine replay checks pass.

## Temporal diagnostic (F1)
At seed 31021, use the archived rank-39 spatial span and the original fixed 1024-state recovery samples. For each recovery method separately, solve with degrees 1, 3, 6 on 15, 30, 60, 120 graded slabs. Use the same analytic lifted source and existing unmodified numerical recovery implementations; quadrature follows the implemented rule max(12, 2p+2). For the temporal comparison, use that method's p=6, 480-slab numerical trajectory as its own fine reference (also solve at p=6, 240 slabs to assess reference sensitivity). Neither reference is the analytical option price or a certified limit. The diagnostic norm integrates squared price differences with a fixed 14-point Gauss--Legendre rule on 120 graded slabs, averaging over the 128 original independent ordinary F1 evaluation states; normalize by the analytical price norm in that same diagnostic norm. Report total analytical price error separately. The empirical slopes are log2(E_J/E_2J); no uniform/asymptotic order is claimed. For sequential recovery in particular, the fine-grid difference is nonnegligible; do not infer a formal rate from the smallest differences. This is a one-seed diagnostic, not a multi-seed population result or a new pricing method.

```bash
python temporal_diagnostic.py /path/to/BRACE-Finance --solver global --out new_temporal_global
python temporal_diagnostic.py /path/to/BRACE-Finance --solver sequential --out new_temporal_sequential
python plot_temporal.py
```
The figure uses the bundled temporal and temporal_sequential CSV files. Both fine-trajectory price arrays and the analytical evaluation arrays are provided in those directories; coarse trials are reported in CSV and can be reproduced from the fixed-space driver. All recovery trajectories satisfy continuity and zero initial correction.

## 500D validation
See validation500/README.md. The completed original-driver reference records are now included. Run the archived-reference verifier from the update root:
```bash
python validation500/verify_500d.py /path/to/BRACE-Finance --records validation500
```
This numerical-analysis extension is included in the consolidated repository. The separate financial-parameter robustness study is in ../robustness. Neither extension changes the frozen solver or benchmark definitions.
