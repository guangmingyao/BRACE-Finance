# BRACE-Finance

**Boundary-aware residual approximation with compressed enrichment and space–time residual recovery for high-dimensional European option pricing.** Research implementation accompanying the BRACE-Finance manuscript. This repository consolidates the manuscript evidence, including the 500-dimensional arithmetic basket extension, serial scaling, temporal refinement, and financial-parameter robustness studies. It does not introduce another pricing algorithm.

BRACE-Finance solves the normalized multi-asset Black–Scholes initial-value problem in log prices. It constructs an exact-trace payoff lift, enriches a smooth working bank by repeated shifted inverse operator actions, compresses in a sampled value–operator graph norm, and solves the correction by continuous polynomial space–time residual minimization on consecutive time slabs. A same-objective globally coupled recovery is an independent diagnostic, not a replacement for the core method. No reference price is used to fit the solver.

## Benchmark organization (current manuscript)

| Example | Case | Contract | Normalized payoff, with $s_i=S_i/K_0$ | Dimensions studied |
|---|---|---|---|---|
| 1 | F1 | Single-asset European call | max(s₁ − 1, 0) | 1 |
| 2 | F2 | Geometric basket | max(exp(mean(x)) − 1, 0) | 8, 100 |
| 3 | F3 | Arithmetic basket | max(mean(s) − 1, 0) | 8, 100, 500 |
| 4 | F4 | Signed spread | max(2/d·(sum of first half − sum of second half) − 0.10, 0) | 8, 50, 100 |
| 5 | F5 | Maximum call | max(max(s) − 1.35, 0) | 8 |

**Numbering change:** the archived implementations and original raw files use the old names F4 = maximum, F5 = signed spread. Their contents are preserved for exact reproduction. All public interfaces and example CSV exports use the current paper convention, with an explicit `legacy_case` column. Never relabel old files in place. See [benchmark definitions](docs/benchmarks.md).

## Install and run

Python 3.12 was used for the archived experiments. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-reproduction.txt
python -m unittest discover -s tests -v
python scripts/verify_data.py
python scripts/verify_extensions.py
python scripts/manifest.py  # verify original release before regenerating data
python -m brace_finance F1 --dimension 1
python -m brace_finance F2 --dimension 100 --seed 31021
python -m brace_finance F3 --dimension 8 --seed 644
python -m brace_finance F4 --dimension 100 --seed 1871 --design transport
python -m brace_finance F5 --dimension 8 --seed 644
```

The CLI fits a complete surface and evaluates a small example grid; it is not a price-reference benchmark. For reusable Python evaluations:

```python
import numpy as np
from brace_finance import fit

predict, rank = fit("F3", 8, seed=644)
x = np.log(np.full((3, 8), 1.05))  # log-normalized asset prices
tau = np.array([0., 0.01, 0.25, 1.])
u = predict(x, tau)               # shape (3, 4), normalized prices
V = 100 * u                       # currency prices, K0 = 100
```

Use a clean one-thread process for computational experiments. The archived serial timing tables are measurements of a particular platform and workload, not universal runtime guarantees. Do not compare the execution times of concurrently run replay trials to the original serial competitors.

## Repository map

- [`examples/F1_single_asset_call`](examples/F1_single_asset_call/README.md) — analytical validation.
- [`examples/F2_geometric_basket`](examples/F2_geometric_basket/README.md) — analytical correlated multivariate control.
- [`examples/F3_arithmetic_basket`](examples/F3_arithmetic_basket/README.md) — nonlinear exercise geometry and numerical reference.
- [`examples/F4_signed_spread`](examples/F4_signed_spread/README.md) — signed payoff, fifth-order enrichment, high-dimensional recovery stability, cost/reuse.
- [`examples/F5_maximum_call`](examples/F5_maximum_call/README.md) — switching-aware maximum lift, sensitivity/stress analysis, specialized direct quadrature.
- `brace_finance/` — small paper-numbered Python API; mathematical solver code is preserved unchanged under `research/legacy/`.
- `research/legacy/` — frozen model, operator actions, basis compression, recovery, independent references, numerical experiments, prerequisite arrays, and historical audit modules.
- `research/validation/` — archived independent analytical/numerical baseline validation and deterministic solution slices.
- `research/numerical_analysis/` — 500D validation, controlled serial dimension scaling and fixed-space temporal diagnostics.
- `research/robustness/` — matched financial-parameter variants of F3, without altering the original model or reference-free recovery.
- `research/comparisons/` — archived polynomial PDE solver and conditional RQMC comparisons, including repeated-query cost.
- `paper/` — manuscript figure/table mapping, original table fragments, references and paper-numbered figures.
- `scripts/` — build public result CSVs, verify records, run studies in isolated output directories.
- `tests/` — public API, exact trace, model definitions, and same-objective recovery tests; GitHub Actions runs the lightweight tests.

## Reproduce results

Read [reproduction guide](docs/reproduction.md) for seed cohorts, reference budgets, output formats and full experiments. Read [algorithm guide](docs/method.md) for the connection between the manuscript methodology and the source files. For example:

```bash
python scripts/reproduce.py F1 ablation --dimension 1 --seed 644
python scripts/reproduce.py F3 validation --dimension 100 --seed 31021
python scripts/reproduce.py F3 validation --dimension 500 --seed 31021
python research/robustness/run_robustness.py corr_high --seed 31021 --out runs/robustness_corr_high
python scripts/reproduce.py F4 stability --dimension 100 --seed 1871
python scripts/reproduce.py F5 resolution --dimension 8 --seed 644
python scripts/reproduce.py F3 comparison --dimension 8 --seed 42021
```

The publication CSVs are provided so readers can inspect results without recomputing expensive references. Replay results are separate from original records, and archived rounded stability/serial cost tables are explicitly marked. The original complete cumulative Stage 19 archive can be imported separately when needed; see the [provenance notes](docs/provenance.md). The author's current edited LaTeX manuscript is maintained independently; no obsolete manuscript is represented as the final submitted paper.

## Citation and license

Use `CITATION.cff` and cite the paper once publication metadata becomes available. The proposed manuscript author order appears in CITATION.cff; verify all publication names before release. No acceptance status, publication date, DOI, or open-source license is asserted. See [LICENSE_NOTE.md](LICENSE_NOTE.md); choose and review an appropriate license before publishing the repository.

## Submission evidence and final timing audit

This is the Python subfolder of the combined Python/MATLAB repository.
The co-author-revised table and figure snapshot lives in
[paper/manuscript_evidence](paper/manuscript_evidence/README.md).
The native MATLAB companion is in [../matlab](../matlab/README.md).
All manuscript accuracy and timing values were obtained using Python.

The final standardized serial timing dataset, including environment,
150 method/seed records, all 30 paired reference/prediction arrays,
source checksums and timing scripts, is at
[research/standardized_timing](research/standardized_timing/README.md).
The fresh standardized timings remain distinct from historical workloads.

```bash
python scripts/verify_manuscript.py --out generated/manuscript_audit
python research/standardized_timing/summarize_verify.py research/standardized_timing/results --out generated/timing_summary
python research/standardized_timing/run_timing.py . --out runs/standardized_timing_new
```

New outputs may differ in elapsed wall-clock time. The archived data are
not overwritten. See the root README for the repository verification status.
