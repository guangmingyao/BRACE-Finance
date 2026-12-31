# BRACE-Finance — native MATLAB research port

Companion implementation for Guangming Yao, **BRACE-Finance: Payoff-adapted space–time residual recovery for high-dimensional European option pricing** (manuscript version December 28, 2026). This is a separately written MATLAB port of the final Python repository, not a replacement for the archived scripts used to generate the manuscript.

## Start here

Unzip the folder and set MATLAB's Current Folder to `matlab/`. Tested platform status: **the Python fixture generation and archive checks ran successfully; no MATLAB/Octave executable was available in the development environment, so MATLAB execution is unverified.** Run the fixtures before research use.

MATLAB R2021b or newer is recommended (implicit expansion, strings/tables, recent plotting functions). The core linear algebra, special functions, quadrature and jet code are MATLAB-native. Scrambled Sobol sampling needs Statistics and Machine Learning Toolbox. Explicit `'iid'` mode permits toolbox-free smoke tests but does **not** reproduce the paper's sampling protocol. No Python runtime is required by the native solver or tests.

```matlab
addpath(pwd);
run_tests();          % cross-language operator, lift, derivative and recovery checks
run_tests('full');    % additionally rebuild a 1D fit on frozen Python states
r = run_example('F1',1,'quick'); % small native fit, IID smoke mode
r = run_example('F3',8,'paper'); % native Sobol, 1024 points, 60 slabs, degree 6
r = run_example('F3',500,'paper'); % structured high-dimensional benchmark
```

## Public benchmark identifiers

| ID | Contract | Normalized payoff | Strike | Manuscript dimensions |
|---|---|---|---:|---|
| F1 | single-asset call | (s1-K)+ | 1 | 1 |
| F2 | geometric basket | (exp(mean(x))-K)+ | 1 | 8,100 |
| F3 | arithmetic basket | (mean(s)-K)+ | 1 | 8,100,500 |
| F4 | signed spread | (2/d sum(first half s)-2/d sum(last half s)-K)+ | .10 | 8,50,100 |
| F5 | maximum call | (max(s)-K)+ | 1.35 | 8 |

Historical Python filenames retain F4=maximum and F5=signed spread. The included fixtures and exported CSV directories follow the **current manuscript** nomenclature.

The benchmark model uses K0=100, T=1, r=.03, volatilities .18+.02*mod(i-1,8), dividend yields .005*mod(i-1,5), and equicorrelation .35. `brace.model` exposes the F3 financial parameter variations. The grouping exploits diagonal-plus-one-factor covariance; general dense covariance not supported in this port.

## Core usage

```matlab
P = brace.model('F4',100);
f = brace.fit(P,'Seed',644,'Design','transport');
x = brace.sample(P,64,42021,'ordinary','sobol');
tau = [.01 .05 .25 .5 1];
[u,residual,Delta,Gamma] = brace.predict(f,x,tau,[1 100]);
[Vref,Uref] = brace.reference(P,x,tau,'Paths',2^15,'Replicates',8);
m = brace.diagnostics(f,x,tau,Vref,Uref);
save('my_fit.mat','f');
```

All x are N-by-d **log normalized spot** states (x=log(S/K0)); times are time to maturity. u is normalized, original currency price is K0*u. Returned Delta and Gamma are physical spot sensitivities, matching corrected equation (21); multiply Gamma by K0 for normalized-coordinate Gamma as in the signed-spread Greek-error table. Analytic spatial derivatives are propagated through the working dictionary. Residuals/Greeks should be queried at positive times; pointwise maturity payoff is assigned exactly, not differentiated.

## Source and manuscript mapping

- `model.m`, `payoff.m`, `sample.m`, `design.m`: benchmark definitions and prescribed Gaussian, interface, narrow, transported and optional D-optimal sampling designs.
- `Jet.m`, `geometry.m`, `H.m`, `lift.m`, `maximum.m`: smooth generator calculus, local diffusion lifts, reduced-correlation maximum lift including the finite-factor defect, analytic lift residual. F5 derivative integrals are numerical threshold approximations as discussed in the paper.
- `cumulants.m`: exact grouped connected-graph cumulants 1–5 from the law of total cumulance. Polynomial group assignments are compressed over equal-size slots; no dense d^5 array. `bank.m`: the original bank order, short-interface enrichments, fifth-order features, maximum auxiliary covariance features, constant and marginal option anchors.
- `basis.m`, `graph.m`, `pinv_scaled.m`: repeated shifted inverse operator actions on payoff and forcing, equilibration, graph-SVD compression, caps and thresholds. No reference price labels enter the fit.
- `source.m`: F5 scaled log-time Chebyshev interpolation with pilot subdivisions.
- `recover.m`, `mesh.m`, `timebasis.m`, `trajectory.m`: continuous polynomial space–time residual least-squares recovery on graded slabs, exact continuity, QR/SVD, optional global QR endpoint-chain minimization, finite-horizon coefficient/value amplification and residual norm. The global solve uses the same quadrature-weighted objective.
- `reference.m`, `direct.m`, `polynomial.m`, `polypredict.m`, `diagnostics.m`: independent closed forms; sign-aligned conditional RQMC; full-covariance maximum GH/GL; direct MC/PCA-RQMC; Hermite-polynomial PDE control and projection/recovery decomposition.

## Experiments

```matlab
run_study('validation','matlab_results','paper');
run_study('stability','matlab_results','paper');
run_study('sampling','matlab_results','paper');
run_study('ablation','matlab_results','paper');
run_study('resolution','matlab_results','paper');
run_study('temporal','matlab_results','paper');
run_study('parameters','matlab_results','paper');
run_comparisons('F3',8,42021,'paper');
run_reuse(42021);
run('examples/plot_F1.m');
```

New results go to a separate directory, not the archived tables. Experiment profiles are provided for representative manuscript investigations, including 500D validation, not a reconstruction of every historical trial/table. The 'quick' profile intentionally changes the budget and random generator. Native MATLAB Sobol sequences, LAPACK/SVD ordering, quadrature roundoff and RNG details differ from SciPy, so the same seed does not guarantee the same sample coordinates or bitwise output. Timings refer only to the environment in which the scripts are executed. The 500D grouped feature routine is mathematically structured but has not been benchmarked in MATLAB; its cost is not certified to match Python.

## Verification and data

`fixtures/*.mat` contain values, full operator actions, selected first/diagonal second log derivatives, lifts/residuals and sensitivity reference arrays produced by the preserved Python implementation on exact same state arrays for F1–F5 (and a 500D F3 feature fixture). The F1 recovery fixture includes the actual graph-normalized samples, forcing quadrature values, and independently computed sequential/global predictions on new states. `run_tests` compares those arrays with MATLAB's own independently assembled features/operators and residual recovery; the optional full test reconstructs the space from the archived basis/recovery coordinates. No fixture reference prices are used to train the native fits. The included `python_fixture_check.txt` records successful Python-only archive checks. `generate_fixtures.py` can regenerate the fixtures from the companion Python repository; ordinary users do not need it.

`benchmarks/python_archive/` contains the original 82 historical CSV files plus the new lift-validation and ablation exports, copied without changing numerical values from the final public-numbered Python example directories. These are **Python manuscript results**, not results generated by MATLAB. Some legacy columns may retain historical naming; see manuscript/repository naming mapping. The archive allows comparison of numerical scale while new MATLAB runs and measurements remain separate. The port has not been run or performance-validated with a licensed MATLAB executable; release it as a MATLAB companion/port pending execution of its included tests, not as an independently verified reproduction of every paper table.

No license is imposed here on the author's unpublished research code or archive. The author should determine licensing before public release.

## Full manuscript evidence and matched-query replay

The authoritative simulation arrays, complete numerical records, model
protocols and figure/table snapshot are in the sibling `python/` tree.
The MATLAB folder includes copies of all public-numbered Python CSV exports
and the standardized 320-query workloads in MATLAB-readable format.
They are archived Python evidence, **not MATLAB results**.

```matlab
read_paper_results('F4')   % available CSV names
T = read_paper_results('F4','F4_gamma_worst_group.csv');
S = read_paper_results('F3','standardized_timing_summary.csv');
verify_paper_results();   % recompute 150 archived errors on 30 paired workloads
r = run_standardized_timing('F3',500,31021,'fixed');
```

`run_standardized_timing` constructs a new native fit and evaluates the
identical archived log-price states and times, scoring against the archived
Python independent reference only after fitting. The native Sobol sequence
and floating point arithmetic need not reproduce the Python fit. MATLAB
study drivers cover representative experiments and shared configurations,
but are not guaranteed to reproduce every historical Python numerical
trajectory or runtime. Native comparisons and timings must be separately
validated before publication. By design, the Python implementation is
the authoritative reproduction route for every manuscript simulation.

## Lift-only diagnostic

The post-review lift-only results and spread ablation medians/worst errors are
included in `benchmarks/lift_validation/`. The 60 MAT files are exact copies
of the Python evaluation arrays (including frozen Python lift values);
the conversion was checked by Python round trips. Use:

```matlab
verify_lift_validation();       % archived Python errors
verify_lift_validation(true);   % additionally test native MATLAB lift
T = read_paper_results('F3','lift_only_summary.csv');
```

Native execution of these routines has not been verified in MATLAB.
