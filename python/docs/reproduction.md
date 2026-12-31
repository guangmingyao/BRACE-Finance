# Reproducibility guide

## Frozen cohorts and study commands

Do not mix the following cohorts in summary statistics. The public names below follow the final manuscript order.

| Study | Examples and dimensions | Seeds | Main records |
|---|---|---|---|
| Component ablations, regression | F1 1D, F2/F3 8D | 644 | Stage15 regression |
| Component ablations, primary | F4 8/50/100D, F5 8D | 644, 744, 844 | Stage15 primary |
| Independent confirmation | F4 100D | 1245, 1345, 1445 | Stage15 confirmation |
| Action cap, sampled rows, slabs and degree | F1 1D, F2/F3 8D, F4 8/100D, F5 8D | Same regression or matched primary/confirmation seeds | Stage17 |
| Independent marching/global control | F1 1D, F2/F3 8D | 1871 | Stage18 |
| Independent marching/global control | F4/F5 8D | 1871, 1971, 2071 | Stage18 |
| Six-seed refinement and transport | F4 100D | 1871, 1971, 2071, 2171, 2271, 2371 | Stage18 |
| Independent analytical and numerical validation | F1 1D, F2/F3 8/100D | 31021, 31031, 31041 | Stage20 |
| 500D validation | F3 500D | 31021, 31031, 31041 | research/numerical_analysis/validation500 |
| Serial scaling | F3 8/100/500D | 31021, 31031, 31041 | research/numerical_analysis/results |
| Fixed-space temporal refinement | F1 1D | 31021 | research/numerical_analysis/temporal* |
| One-at-a-time parameter robustness | F3 8D | 31021, 31031, 31041 | research/robustness/records |
| Polynomial PDE / direct reference comparison | F3/F4 8D | 42021, 42031, 42041 | Stage22 |
| Repeated query workloads | F4 100D | 42021, 42031, 42041 | Stage22 |

`python scripts/reproduce.py --help` lists the supported studies. Use the seed and dimension specified in the table. Outputs go to `runs/` and never overwrite original evidence. Stage15 regression/primary reuse the frozen Stage14 records; confirmation generates independent references. Stage17 compares fixed spatial/time choices using matching archived fits and reference arrays. Stage18 and Stage20 use the same original study function with different independent seeds; do not call a new seed a published trial.

For the original frozen high-dimensional stability batch, run in a disposable copy of `research/legacy`:

```bash
JOBS=4 bash run_all18.sh
python serial18.py
```

The first script can parallelize accuracy experiments; only run the second script when no concurrent numerical experiments are occupying the machine. Stage18 references at 100D use 65,536 residual Gaussian samples per scramble and eight independent scrambles; the full experiment can require substantial time and memory. For F5, independent high-order conditional quadrature is used rather than the strict reduced-correlation lift. Historical serial times are preserved separately as printed in the paper; newly timed results will differ.

## Verify existing data

From the root:

```bash
python scripts/build_tables.py
python scripts/build_extension_tables.py
python scripts/verify_data.py
python scripts/verify_extensions.py
python -m unittest discover -s tests -v
```

For more expensive replays:
The archival ablation and resolution trajectory checks can also be run with `cd research/legacy && python verify_stage15_results.py` and, from the repository root, `python scripts/verify_resolution.py`. The resolution check replaces the unrelated historical cumulative manifest test with this package’s own manifest.

```bash
cd research/validation
python verify_stage20.py --base ../legacy
cd ../comparisons
python verify22.py
```

The first reconstructs 30 archived coefficient trajectories, tests continuity and price replay, recomputes projection/recovery and residual errors, checks the independently computed reference subsets, and verifies the five solution slices. It also regenerates tables in its own archival directory. The second verifies archived comparison arrays and independently refits BRACE and Hermite polynomial comparators. Neither re-runs the full high-budget stochastic reference for every record. For a clean check of legacy modules, `cd research/legacy && python -m unittest discover -v`.

## Error definition and arrays

Ordinary primary relative RMS is the Frobenius norm of the error divided by the Frobenius norm of the reference, over the independent ordinary states and times 0.01, 0.05, 0.25, 0.5 and 1. The nine-point time array for the broader tests adds maturity and shorter positive times. Narrow-interface sets are deliberately different evaluation laws. Reference uncertainties reflect finite quadrature order differences or independent scramble variability; zero for F1/F2 means an analytical reference.

NPZ arrays are NumPy compressed archives, loaded with `allow_pickle=False`. In Stage18/20, `*_pred.npz` holds `t`, `x_fixed`, `x_narrow`, `fixed__march60` etc.; `*_reference.npz` holds `fixed_Y`, `fixed_U` and narrow counterparts. `*_fit.npz` contains basis coefficients `C`, selected assets, incoming traces and time-polynomial coefficients. Stage22 arrays include batches, the five evaluation times, per-method price predictions and maturity traces, independent reference prices and uncertainties. Original raw files use legacy case IDs.

Projection error and recovery gap are separate normalized Euclidean errors on held-out samples; their squares add to the total squared error for the retained span (up to numerical truncation). Independently reported medians need not satisfy this identity exactly. Archived code retains pricing and sensitivity diagnostics without clipping or postprocessing fitted prices.

## Cost protocol

The archived serial Stage17 and Stage18 comparisons and Stage22 repeated batch results charge standalone offline and online components, one BLAS thread; reference construction and diagnostic costs are excluded from all timed competing methods. Stage22 provides independent total-degree Hermite PDE pricing at 8D and direct conditional RQMC at equal price batches, plus one, two and three query batches at 100D. No claim is made of superiority to analytical prices, dedicated maximum quadrature, or all published numerical PDE solvers. New replays generate fresh timings.

## Extensions

The 500D F3 validation uses the existing PDE study with an explicitly selected reference budget of 65,536 points per scramble and eight scrambles. The serial scaling study uses a common 64-state by nine-time query workload for all dimensions. The F1 temporal diagnostic holds the spatial span fixed and separates temporal trajectory differences from total analytical price errors. See `research/numerical_analysis/README.md` for exact replay commands.

The financial-parameter study is separate from the frozen five benchmarks: one parameter is changed at a time with the full 8D F3 construction and three matched seeds. See `research/robustness/README.md`. Its parallel trials are not a cost comparison.

### Final submission timing and manuscript table checks
Run from `python/`:
```bash
python scripts/verify_manuscript.py --out generated/manuscript_audit
python research/standardized_timing/run_timing.py . --out runs/standardized_timing_new
python research/standardized_timing/summarize_verify.py runs/standardized_timing_new --out generated/timing_new
```
Original values, source hashes and environment are in
`research/standardized_timing/`. Do not overwrite the original data or
substitute the fresh values for the historical times. The table and figure
index in `paper/manuscript_evidence/` gives the data locations.

### Lift-only comparison and F4 ablation worst errors

From the Python directory, run
```bash
python research/lift_validation/lift_only_audit.py --out runs/lift_validation
python scripts/verify_manuscript.py --out generated/manuscript_audit
```
The new diagnostic evaluates the original lift only, without recovery or
reference regeneration. It recomputes 60 groups and 63 F4 errors using the
original matched prediction/reference arrays.
