# BRACE-Finance: 500-dimensional arithmetic-basket validation

This is an add-on to the manuscript-aligned BRACE-Finance GitHub package, not a new solver stage. Public and archival identifiers for this example agree (F3). The frozen model and method have not been changed.

## Frozen protocol

- Model: `Model('F3',500)` in the existing `research/legacy/models.py`; normalized strike 1, risk-free rate 0.03, maturity 1, equal asset weights, the same repeated heterogeneous volatility/dividend pattern, and the same 0.35 equicorrelation.
- Three seeds: 31021, 31031, 31041, the existing F3 validation cohort's seed IDs, with new 500D states and references. A common seed ID across different dimensions is not a guarantee of identical states.
- Same full payoff and source shifted action union, fifth-order grouped cumulants, graph compression, fixed 1024-row design, four marginal asset selections, 60 graded slabs, degree six, 14 quadrature nodes. Both sequential and global residual recoveries are repeated.
- 64 ordinary and 64 narrow-interface held-out states per seed, nine evaluation times, five primary positive times.
- Independent sign-aligned conditional RQMC: 65,536 residual Gaussian samples per scramble, eight scrambles (same budget as F3 100D). The numerical reference remains uncertain, not exact. Fits are saved before computing references.
- The only changes to the PDE experiment driver are admitting 500D and explicitly selecting the 100D reference budget at 500D. The efficient reference cross-check additionally reuses the identical residual Gaussian samples across times and state sets, without changing the scalar integration formula, scramble IDs, conditional covariance, control coefficient or sample counts. The cross-check was tested against the original reference function at 100D. It uses an initial lower-budget check (2^13 per scramble) and a final 2^16-per-scramble calculation.
- Original 100D and 8D evidence remains in the manuscript-aligned repository. No result in the published table is overwritten.

## Reproduce in a disposable copy

In an environment with the reproduction dependencies installed, run from this directory (or use the root public validation command). Run, with one thread and no concurrent workload if recording timings:

```bash
python run_500d.py /path/to/BRACE-Finance --seed 31021 --out fresh_500d
python run_500d.py /path/to/BRACE-Finance --seed 31031 --out fresh_500d
python run_500d.py /path/to/BRACE-Finance --seed 31041 --out fresh_500d
python verify_500d.py /path/to/BRACE-Finance --records fresh_500d
```

The optimized reference re-evaluation and replay diagnostics for the supplied archived fits can be run directly:

```bash
python reused_reference_check.py /path/to/BRACE-Finance --seed 31021 --power 16 --records fresh_500d
python reused_reference_check.py /path/to/BRACE-Finance --seed 31031 --power 16 --records fresh_500d
python reused_reference_check.py /path/to/BRACE-Finance --seed 31041 --power 16 --records fresh_500d
python evaluate_reference.py /path/to/BRACE-Finance --power 16 --records fresh_500d
```

The original records can be replayed with evaluate_reference.py by omitting the --records option. The data include fitted coefficients, held-out states, predictions, numerical references, uncertainty arrays, logs, and per-method metrics. Reference uncertainty is an estimated RMS standard error across independent scrambles; it is not a certified bound.

Some calculations ran concurrently. Recorded timings are diagnostic only, not a controlled dimension-scaling or competitor comparison. No claim of general dense-covariance performance is made; the feature grouping exploits the benchmark-specific covariance structure. No license or publication change is made.

## Completed validation and scope

The bundled three-seed results use the completed high-budget reused-reference evaluations. All six fitted trajectories (sequential and global per seed) were replayed at both independent evaluation laws; exact zero-time payoff, slab continuity, price reconstruction and the projection/recovery squared-error decomposition were checked. The original slower reference invocation was also started for independent checking; its log may end after the fit or while computing references because the mathematically identical reused-draw reference is what supplies the completed records here. Full original-driver timing records are not required for the accuracy table and are not claimed in this add-on.

See comparison_summary.csv for the manuscript-ready three-seed medians and comparison_by_seed.csv for individual trials. The p13 files are exploratory checks; use p16 for the final table. The 8D and 100D rows are recovered from the original Stage20 archived data.

Update: the three slower original-driver reference runs subsequently completed. The original reference arrays and per-trajectory records are now included. The original and reused reference arrays agree to roundoff (see ../reference_equivalence.json). All 12 method/law records were replayed by verify_500d.py, including initial payoff, pricing metrics, and global objective ordering (see ../verify_500d_original.log). The original validation timings are not used for the new serial dimension-scaling comparison.
