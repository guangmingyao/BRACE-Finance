# BRACE-Finance

Research software accompanying the BRACE-Finance manuscript on high-dimensional European option pricing by continuous space–time residual recovery. BRACE (Boundary-aware Residual Approximation with Compressed Enrichment) is extended from bounded-domain parabolic problems to correlated whole-space Black–Scholes pricing.

## Repository layout

| Directory | Contents |
|---|---|
| [python/](python/README.md) | Authoritative numerical implementation, benchmark drivers, all preserved manuscript simulation records, references, predictions, timing logs, tests and reproduction instructions |
| [matlab/](matlab/README.md) | Native MATLAB companion, all five contracts, operator-adapted lifting/enrichment/recovery, sensitivities, independent methods, cross-language fixtures and readable copies of the Python numerical results |
| [python/paper/manuscript_evidence/](python/paper/manuscript_evidence/README.md) | 35 table blocks and 12 figures from the co-author-revised manuscript snapshot, index by LaTeX label, table-to-data mapping and recomputed diagnostics |
| [python/research/standardized_timing/](python/research/standardized_timing/README.md) | Final standardized wall-clock timing study, complete matched price arrays, hardware/software environment and scripts |
| [python/verification/](python/verification/) | Current and previous Python verification logs |
| [matlab/VALIDATION.md](matlab/VALIDATION.md) | Scope of MATLAB verification and outstanding native execution tests |

### Benchmarks

| ID | Contract | Dimensions |
|---|---|---|
| F1 | Single-asset European call | 1 |
| F2 | Geometric basket | 8, 100 |
| F3 | Arithmetic basket | 8, 100, 500 |
| F4 | Signed spread | 8, 50, 100 |
| F5 | Maximum call | 8 |

The public identifiers match the manuscript. Historical Python source/filenames use F4=maximum and F5=spread; they remain unchanged to preserve reproducibility. Public exports carry both identifiers. The five original payoffs and model parameters are unchanged.

## Python quick start

Python 3.12 is recommended; exact recorded numerical dependency versions are pinned. From the repository root:

```bash
cd python
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
python scripts/manifest.py
python -m unittest discover -s tests -v
python scripts/verify_data.py
python scripts/verify_extensions.py
python scripts/verify_resolution.py
python research/lift_validation/lift_only_audit.py --out runs/lift_validation
python scripts/verify_manuscript.py --out generated/manuscript_audit
python -m brace_finance F1 --dimension 1
python scripts/reproduce.py F3 validation --dimension 500 --seed 31021
```

See [the experimental protocols](python/docs/reproduction.md) for additional ablation, comparison, stability and refinement commands. The final standardized timing study runs fresh fits against the same evaluation workloads:

```bash
python research/standardized_timing/run_timing.py . --out runs/standardized_timing_new
python research/standardized_timing/summarize_verify.py runs/standardized_timing_new --out generated/timing_new
```

Elapsed times depend on hardware and host load. Do not substitute new timings for the archived paper values without documenting the new environment.

## MATLAB quick start

In MATLAB R2021b or newer, change Current Folder to `matlab/`. Scrambled Sobol sampling requires Statistics and Machine Learning Toolbox. Quick IID samples are only smoke checks.

```matlab
addpath(pwd);
run_tests();
run_tests('full');
r = run_example('F1',1,'quick');
r = run_example('F3',500,'paper');
T = read_paper_results('F4','F4_gamma_worst_group.csv');
verify_paper_results();
verify_lift_validation();
```

The MATLAB source is an independent native port, not a claim of bitwise agreement or experimental equivalence. **No MATLAB/Octave runtime was available to execute it.** All reported manuscript results, including timing, remain Python results. The MATLAB archive reader makes the original evidence accessible without Python. The MAT conversion was checked for exact equality in Python; MATLAB-native verification still needs execution.

## Verification and scope

Current release: 5 public Python tests passed in the final package; 123 legacy tests passed in the original numerical validation environment; 30 independent validation fits, 90 reconstructed stability fits, 78 original comparison rows, the 500D and financial parameter experiments, and archived resolution data passed the existing verifiers. All 150 standardized timing method/seed metrics were checked from saved arrays. Source checksums for those timed routines match. The manuscript audit additionally verifies 12 Gamma rows, 11 near-maturity rows, 18 temporal rates and the independent F1–F3 validation tables. The numerical data are not fabricated or retimed to match printed values. The older Stage18 raw trajectories were regenerated in the previous archive reconstruction and verified against the published rounded accuracy table; historical manuscript cost fragments and later fresh timings are recorded separately rather than treating regenerated timings as the originals.

The evidence snapshot is from the co-author-revised LaTeX version, not a claim that the independently uploaded final journal submission was retrieved. It preserves original table labels (some retain historical F4/F5 names), facilitating checks after manual edits. See [provenance](python/docs/provenance.md).

The lift-only comparison and the expanded F4 worst-error ablation table are reproduced from independent archived grids and original fitted prices. See [lift validation](python/research/lift_validation/README.md).

Both folders preserve the original BRACE lifting, shifted inverse actions, graph compression and slabwise residual recovery. The solver and benchmark definitions remain unchanged; the new diagnostic is a separate reference-independent lift evaluation and retrospective error assessment.


## Citation

If you use BRACE-Finance in your research, please cite:

Rubasinghe Kattadige Kalani, Yumeng Ren, Yan Ma, and Guangming Yao (2026). *BRACE-Finance: Payoff-adapted space-time residual recovery for high-dimensional European option pricing.* Manuscript.

Citation metadata is available in [CITATION.cff](CITATION.cff).

## Licensing

See [LICENSE_NOTE.md](LICENSE_NOTE.md) for the current licensing status.