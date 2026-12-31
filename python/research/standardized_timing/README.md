# BRACE-Finance: final standardized timing audit

This is a **new, separate timing cohort**, not a replacement of the archived numerical experiments. It uses the final manuscript benchmark identifiers: F1 single-asset, F2 geometric basket, F3 arithmetic basket, F4 signed spread (legacy F5), F5 maximum (legacy F4). No payoff or model definition is changed.

## Protocol

- Every case and dimension in the manuscript: F1 1D; F2 8D/100D; F3 8D/100D/500D; F4 8D/50D/100D; F5 8D.
- Three matched seeds per dimension: 31021, 31031, 31041 (F1–F3); 644, 744, 844 (F4–F5). The same first 64 ordinary archived evaluation states and five primary positive maturity times, 0.01, 0.05, 0.25, 0.5, 1.0, are used for each method within a trial. Exactly 320 prices per trial.
- Fixed BRACE in all dimensions; transported recovery for F4–F5. No model or algorithm configuration is selected from reference errors. The full baseline space–time residual algorithm is rebuilt for every fit; both grouped-cache functions are cleared beforehand. A tiny BLAS and Sobol warm-up is done once. Models and query inputs are already in memory at the start of each solver timer.
- One Python process, one BLAS thread, sequential method runs, rotating trial and method order across seed cohorts. No other experimental job is intentionally launched concurrently.
- Time is elapsed wall-clock seconds, measured with time.perf_counter. Setup includes full working-bank construction, enrichment, compression, source assembly and slab recovery, plus method-specific preprocessing; evaluation computes all 320 prices. Total is calculated per trial before summarizing. Direct pricing has no reusable offline fit. All direct pricing preprocessing is charged to its evaluation timer.
- For analytical controls, the exact pricing formula is explicitly timed; for weighted baskets, use conditional RQMC at 2^12 and 2^14 paths across 4 scrambles. For the 100D signed spread, additionally time 2^10 conditional RQMC, and plain MC and PCA RQMC at three budgets; use the archived fixed control coefficient. For the maximum, time the same three MC and PCA RQMC budgets and the 12x48 and 24x96 GH/GL quadrature. For F3 and F4 in 8D, time the independent polynomial PDE reference competitors with degrees 3–5 and 4096 payoff samples. Direct simulation seeds are offset from archived reference seeds; no reference estimates are passed to pricing routines.
- Reference generation, error scoring, Python process startup, writing files and checking archived trajectories are excluded from the timing. Reference prices are the subset of the independent archived reference from the corresponding original experiment. All fresh BRACE predictions are checked against their matching archived predictions after the timed calls. A direct integration discrepancy smaller than the reference uncertainty is not a certified numerical error.
- The processor model, available logical processors, memory, OS and numerical library versions are recorded in the actual run's environment.json. The older timings cannot be retrospectively attributed to exactly the same physical hardware. Timing ranges describe variation across the three paired seeds, including varying shared-host load; they are not confidence intervals.

## Reproduction

This directory is included in the Python implementation. Run from the python/ directory, or pass its absolute path to the timing runner. Install the pinned reproduction environment first.

    python research/standardized_timing/run_timing.py . --out runs/results_new
    python research/standardized_timing/summarize_verify.py runs/results_new --out generated/summaries_new

The runner uses the legacy implementation and existing independent reference archives inside the repository. It does not modify the historical result arrays. The new output directory must not already contain records.csv. The delivered results are the performed timed runs, not synthetic estimates.

## Manuscript integration

See manuscript_update.tex for the recommended paragraph for Section 4.1. Upload summaries/timing_all_benchmarks.tex to Overleaf for the central standardized timing table. The five detailed summaries/timing_comparison_F*.tex are optional, and may replace older numerical timing comparisons only after updating surrounding workload descriptions, cohort and numeric discussion. They should not silently replace the original tables while leaving the older 9-time-point or three-batch protocols in their captions. The 100D six-seed stability comparison and the separately measured repeated-query study have different experimental designs and remain separate.

Use the full-precision CSVs for reporting or recomputing metrology. Each method's median setup, median evaluation and median total are separate statistics. For example, the median setup and median evaluation need not sum to the median total.

## Files

- run_timing.py: serial timing driver.
- summarize_verify.py: completeness/consistency/price-array verification and table generation.
- run.log: stdout from the timed process.
- results/records.csv: individual trial metrics and time components.
- results/environment.json: exact run environment.
- results/*_prices.npz: matched states, times, reference arrays and fresh predictions, public identifier naming.
- summaries/summary.csv: median/min/max time and pricing discrepancy for every method.
- summaries/timing_report.md: readable comparison report.
- summaries/timing_*.tex: manuscript-ready tables, with seconds in headings.
- summaries/verification.txt: verification receipt.

The timing audit concerns the implemented methods and selected structured covariance model. It does not establish uniform cost scaling or dominance over other PDE algorithms.

The selected original source files are fingerprinted in source_sha256.txt. Numerical verification passed; generated LaTeX tables passed structural checks but could not be compiled locally because the TeX format was unavailable. Use the existing Overleaf project to compile the insertions.
