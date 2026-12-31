# BRACE-Finance final serial timing study

All prices evaluated on 64 archived, independent ordinary states at five positive times (0.01, 0.05, 0.25, 0.5, 1.0): 320 prices per trial.
Every method in a comparison uses identical states, times, model, and reference array. All BRACE fits were freshly recomputed without reference labels; their predictions were compared with the archived trajectories only after the timed operations.
The machine and software are documented in results/environment.json; the timing range includes variation over three independent seeds, not repeated identical inputs.
Model initialization, Python startup, reference generation, file writing, and error scoring are outside solver timers. Direct methods run without an offline fit; their precomputation is charged to evaluation.

Validated 150 method/seed runs, 30 paired benchmark workloads, and 14 BRACE design/dimension groups.

## Baseline and transported recovery

| Case | d | Design | Rank | Setup (s) | Eval. (s) | Total (s) | Min–max total (s) | Median relative RMS |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| F1 | 1 | fixed | 39 | 0.754 | 0.008 | 0.762 | 0.622–1.485 | 1.30e-05 |
| F2 | 8 | fixed | 53 | 1.333 | 0.007 | 1.341 | 1.262–1.349 | 1.07e-05 |
| F2 | 100 | fixed | 45 | 1.097 | 0.020 | 1.112 | 1.081–1.220 | 1.17e-05 |
| F3 | 8 | fixed | 53 | 3.253 | 0.068 | 3.320 | 3.074–3.813 | 2.10e-05 |
| F3 | 100 | fixed | 45 | 4.074 | 0.128 | 4.193 | 3.742–5.210 | 1.24e-05 |
| F3 | 500 | fixed | 45 | 24.694 | 1.556 | 26.687 | 24.702–27.214 | 1.03e-05 |
| F4 | 8 | fixed | 53 | 3.637 | 0.066 | 3.749 | 2.965–4.677 | 1.70e-04 |
| F4 | 8 | transported | 53 | 3.747 | 0.104 | 3.851 | 3.392–3.905 | 1.14e-04 |
| F4 | 50 | fixed | 45 | 3.863 | 0.085 | 3.967 | 3.740–4.001 | 2.59e-04 |
| F4 | 50 | transported | 45 | 3.381 | 0.109 | 3.495 | 3.345–4.093 | 3.61e-04 |
| F4 | 100 | fixed | 45 | 4.959 | 0.133 | 5.092 | 4.029–6.349 | 2.27e-03 |
| F4 | 100 | transported | 45 | 5.187 | 0.119 | 5.305 | 4.686–5.318 | 7.21e-04 |
| F5 | 8 | fixed | 53 | 24.052 | 0.402 | 24.454 | 22.116–25.299 | 2.40e-04 |
| F5 | 8 | transported | 53 | 25.364 | 0.538 | 25.865 | 24.165–28.161 | 1.98e-04 |

## Matched comparisons — F1

| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | BRACE fixed | 1.30e-05 | 1.65e-05 | 0.00e+00 | 0.754 | 0.008 | 0.762 |
| 1 | Analytical | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | 1.13e-04 | 1.13e-04 |

## Matched comparisons — F2

| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | BRACE fixed | 1.07e-05 | 1.13e-05 | 0.00e+00 | 1.333 | 0.007 | 1.341 |
| 8 | Analytical | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | 1.01e-04 | 1.01e-04 |
| 100 | BRACE fixed | 1.17e-05 | 1.29e-05 | 0.00e+00 | 1.097 | 0.020 | 1.112 |
| 100 | Analytical | 0.00e+00 | 0.00e+00 | 0.00e+00 | 0 | 1.92e-04 | 1.92e-04 |

## Matched comparisons — F3

| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | BRACE fixed | 2.10e-05 | 2.82e-05 | 5.63e-07 | 3.253 | 0.068 | 3.320 |
| 8 | Polynomial PDE p=3 | 8.39e-02 | 8.90e-02 | 5.63e-07 | 0.149 | 0.001 | 0.150 |
| 8 | Polynomial PDE p=4 | 5.14e-02 | 5.42e-02 | 5.63e-07 | 0.661 | 0.003 | 0.665 |
| 8 | Polynomial PDE p=5 | 5.80e-02 | 6.87e-02 | 5.63e-07 | 3.241 | 0.007 | 3.247 |
| 8 | Conditional RQMC 2^12 x 4 | 7.29e-06 | 9.26e-06 | 5.63e-07 | 0 | 0.345 | 0.345 |
| 8 | Conditional RQMC 2^14 x 4 | 2.04e-06 | 4.00e-06 | 5.63e-07 | 0 | 1.813 | 1.813 |
| 100 | BRACE fixed | 1.24e-05 | 1.33e-05 | 6.35e-07 | 4.074 | 0.128 | 4.193 |
| 100 | Conditional RQMC 2^12 x 4 | 9.69e-06 | 1.66e-05 | 6.35e-07 | 0 | 0.836 | 0.836 |
| 100 | Conditional RQMC 2^14 x 4 | 2.62e-06 | 2.92e-06 | 6.35e-07 | 0 | 3.294 | 3.294 |
| 500 | BRACE fixed | 1.03e-05 | 1.32e-05 | 1.16e-06 | 24.694 | 1.556 | 26.687 |
| 500 | Conditional RQMC 2^12 x 4 | 1.74e-05 | 1.80e-05 | 1.16e-06 | 0 | 4.296 | 4.296 |
| 500 | Conditional RQMC 2^14 x 4 | 3.11e-06 | 4.52e-06 | 1.16e-06 | 0 | 18.969 | 18.969 |

## Matched comparisons — F4

| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | BRACE fixed | 1.70e-04 | 1.77e-04 | 2.98e-06 | 3.637 | 0.066 | 3.749 |
| 8 | BRACE transported | 1.14e-04 | 1.72e-04 | 2.98e-06 | 3.747 | 0.104 | 3.851 |
| 8 | Polynomial PDE p=3 | 1.54e-01 | 1.71e-01 | 2.98e-06 | 0.205 | 0.001 | 0.206 |
| 8 | Polynomial PDE p=4 | 1.22e-01 | 1.24e-01 | 2.98e-06 | 0.874 | 0.004 | 0.877 |
| 8 | Polynomial PDE p=5 | 1.07e-01 | 1.14e-01 | 2.98e-06 | 2.964 | 0.007 | 2.971 |
| 8 | Conditional RQMC 2^12 x 4 | 3.59e-05 | 3.71e-05 | 2.98e-06 | 0 | 0.468 | 0.468 |
| 8 | Conditional RQMC 2^14 x 4 | 8.85e-06 | 1.37e-05 | 2.98e-06 | 0 | 1.834 | 1.834 |
| 50 | BRACE fixed | 2.59e-04 | 7.68e-04 | 5.87e-05 | 3.863 | 0.085 | 3.967 |
| 50 | BRACE transported | 3.61e-04 | 5.55e-04 | 5.87e-05 | 3.381 | 0.109 | 3.495 |
| 50 | Conditional RQMC 2^12 x 4 | 2.87e-04 | 3.84e-04 | 5.87e-05 | 0 | 0.706 | 0.706 |
| 50 | Conditional RQMC 2^14 x 4 | 2.54e-04 | 2.85e-04 | 5.87e-05 | 0 | 2.981 | 2.981 |
| 100 | BRACE fixed | 2.27e-03 | 8.98e-03 | 2.12e-04 | 4.959 | 0.133 | 5.092 |
| 100 | BRACE transported | 7.21e-04 | 9.49e-04 | 2.12e-04 | 5.187 | 0.119 | 5.305 |
| 100 | MC 2^10 x 4 | 3.94e-02 | 4.15e-02 | 2.12e-04 | 0 | 0.069 | 0.069 |
| 100 | MC 2^12 x 4 | 3.13e-02 | 5.76e-02 | 2.12e-04 | 0 | 0.282 | 0.282 |
| 100 | MC 2^14 x 4 | 1.93e-02 | 5.97e-02 | 2.12e-04 | 0 | 1.306 | 1.306 |
| 100 | PCA_RQMC 2^10 x 4 | 6.28e-03 | 1.31e-02 | 2.12e-04 | 0 | 0.188 | 0.188 |
| 100 | PCA_RQMC 2^12 x 4 | 5.41e-03 | 7.12e-03 | 2.12e-04 | 0 | 0.487 | 0.487 |
| 100 | PCA_RQMC 2^14 x 4 | 2.54e-03 | 4.11e-03 | 2.12e-04 | 0 | 1.768 | 1.768 |
| 100 | Conditional RQMC 2^10 x 4 | 3.73e-03 | 3.79e-03 | 2.12e-04 | 0 | 0.295 | 0.295 |
| 100 | Conditional RQMC 2^12 x 4 | 1.55e-03 | 1.68e-03 | 2.12e-04 | 0 | 0.952 | 0.952 |
| 100 | Conditional RQMC 2^14 x 4 | 4.36e-04 | 6.94e-04 | 2.12e-04 | 0 | 3.508 | 3.508 |

## Matched comparisons — F5

| d | Method | Median RMS | Worst RMS | Reference uncertainty (median) | Setup (s) | Eval. (s) | Total (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | BRACE fixed | 2.40e-04 | 2.65e-04 | 5.42e-11 | 24.052 | 0.402 | 24.454 |
| 8 | BRACE transported | 1.98e-04 | 2.08e-04 | 5.42e-11 | 25.364 | 0.538 | 25.865 |
| 8 | MC 2^10 x 4 | 7.96e-03 | 1.08e-02 | 5.42e-11 | 0 | 0.121 | 0.121 |
| 8 | MC 2^12 x 4 | 3.17e-03 | 3.84e-03 | 5.42e-11 | 0 | 0.481 | 0.481 |
| 8 | MC 2^14 x 4 | 1.86e-03 | 3.96e-03 | 5.42e-11 | 0 | 1.866 | 1.866 |
| 8 | PCA_RQMC 2^10 x 4 | 8.04e-04 | 8.37e-04 | 5.42e-11 | 0 | 0.156 | 0.156 |
| 8 | PCA_RQMC 2^12 x 4 | 3.27e-04 | 3.39e-04 | 5.42e-11 | 0 | 0.529 | 0.529 |
| 8 | PCA_RQMC 2^14 x 4 | 1.06e-04 | 1.23e-04 | 5.42e-11 | 0 | 2.387 | 2.387 |
| 8 | GH/GL 12 x 48 | 1.81e-07 | 1.88e-07 | 5.42e-11 | 0 | 0.069 | 0.069 |
| 8 | GH/GL 24 x 96 | 5.42e-11 | 6.06e-11 | 5.42e-11 | 0 | 0.297 | 0.297 |

## Interpretation
This study measures a warm-process, fixed-model price-only batch. All reported times are wall-clock seconds, not maturity years. No timings of the expensive reference generation are included. The results do not constitute an asymptotic complexity or speedup guarantee; timing varies with processor allocation and host load. The separate historical stability, temporal refinement and repeated-query experiments use their original workload and are not replaced by these tables. Absolute accuracy comparisons below the reference uncertainty should be treated cautiously.
