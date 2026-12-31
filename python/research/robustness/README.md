# Financial-parameter robustness (F3, 8D)

This study varies one financial parameter at a time, without modifying the
five original benchmark contracts. The reference F3 model has normalized
strike K=1, volatility pattern 0.18+0.02(i mod 8), and 0.35 equicorrelation.
The six variants are:

| Configuration | Strike | Volatility multiplier | Common off-diagonal correlation |
|---|---:|---:|---:|
| baseline | 1 | 1 | 0.35 |
| strike_low | 0.8 | 1 | 0.35 |
| strike_high | 1.2 | 1 | 0.35 |
| vol_low | 1 | 0.75 | 0.35 |
| vol_high | 1 | 1.25 | 0.35 |
| corr_low | 1 | 1 | 0.10 |
| corr_high | 1 | 1 | 0.70 |

The risk-free and dividend rates, maturity, equal weights, model structure,
and all numerical parameters are fixed. The drift and covariance are
recomputed consistently when volatility changes. The one-factor grouped
cumulants use the specified correlation rather than the frozen baseline
loading; the baseline source is unmodified. Unit tests compare grouped
cumulants, gradients and generator actions with the dense formula.

Three matched seeds (31021, 31031, 31041) are used for every configuration.
The ordinary spatial state locations agree across variants; the near-strike
sample proposal follows each contract's actual exercise interface. The basis
and coefficients are rebuilt separately for each model, with no price labels,
using the full action and anchor construction, 1024 sampled rows, 60 graded
slabs, temporal degree six, and 14 quadrature nodes. Each independent reference
uses 2^15 conditional residual Gaussian points per scramble and eight scrambles,
at the same 128 ordinary and 128 narrow held-out states and nine times as the
baseline. Primary relative RMS is measured at the five positive primary times.
Predictions were frozen before the reference calculation. The three reproduced
baseline trials are a matched control, not an extra independent cohort.

From the root, run for example:

```bash
python research/robustness/run_robustness.py strike_high --seed 31021 --out runs/robustness
python research/robustness/run_robustness.py corr_high --seed 31021 --out runs/robustness
python research/robustness/verify_robustness.py
```

To recreate all 21 runs in a fresh directory, run from the root (sequential
execution is fine; parallel execution is permitted since these are accuracy
experiments):

```bash
while read config seed; do
    python research/robustness/run_robustness.py "$config" --seed "$seed" --out runs/robustness
done < research/robustness/jobs.txt
python research/robustness/summarize.py --records runs/robustness --out runs/robustness
python research/robustness/verify_robustness.py --records runs/robustness
```

The archived records contain per-seed model parameters, basis and temporal
coefficients, state samples, predictions, numerical reference estimates and
standard errors, and price, projection, recovery and stress diagnostics.
The finite scramble standard error is not a rigorous error bound. These
tests cover one structured covariance family at 8D; they are not an
arbitrary-covariance robustness result and do not establish parameter
generalization without refitting. No performance claim is made from the
parallel run logs.

## Results

All 21 trials completed. The rank is 53 for all configurations, and the
median ordinary relative RMS ranges from 1.258e-5 to 4.424e-5. The highest
individual ordinary RMS is 9.374e-5 (strike_low, seed 31021), driven
primarily by the recovery gap; it is retained. Median reference uncertainty
ranges from 3.808e-7 to 9.492e-7. Median narrow-interface RMS ranges from
3.135e-5 to 7.790e-5. The numerical data are not statistical tail guarantees.
See robustness_summary.csv and robustness_trials.csv. The new paper fragment
is ../../paper/extensions/financial_robustness.tex.
