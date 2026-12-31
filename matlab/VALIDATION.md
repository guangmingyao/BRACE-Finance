# Verification status

1. Inspected the final public Python repository and manuscript numbering.
2. Successfully executed the original Python package to generate six feature/lift/derivative fixtures (including the 500D arithmetic basket) and one F1 60-slab sequential/global fixed-space replay. The Python fixture checks completed successfully; see fixtures/python_fixture_check.txt.
3. Archived 82 original public-numbered CSV files, kept separate from all future MATLAB runs.
4. Reviewed MATLAB implementation against the corresponding Python routines and manuscript equations. MATLAB and GNU Octave were unavailable in the workspace; MATLAB tests were not executed. No claims of achieved MATLAB accuracy, runtime, or bitwise agreement are made.
5. Run `run_tests()` in MATLAB, review any reported deviations, then run `run_tests('full')`. Run new comparisons under matched MATLAB workloads and report those data separately from the paper.

The fixed-space F1 replay uses identical stored sampling matrices to compare recovery rather than relying on unstable basis orientation or cross-language random sequences. The native full fit accepts BasisStates/RecoveryStates through an options struct for same-input replays.

Additional independent Python-only check: the symmetric monomial grouping and generator contractions in the MATLAB design were checked algebraically against grouped Python cumulants for F3 in 500D and F4 in 100D, at three feature scales and orders 1–5. Both cases passed (fixtures/python_grouped_math_check.txt). This validates the grouping identities on these test inputs, not the MATLAB execution.

The combined release additionally includes all public CSV exports,
30 exact NPZ-to-MAT conversions and independent Python round-trip checks,
plus a MATLAB archive reader and matched-query timing driver. The
additional MATLAB routines and expanded study cohorts remain
execution-unverified.

The lift-validation release adds 60 archive grids converted to MAT files
with exact Python round-trip checks, the archived lift-only and full-fit
errors, and the F4 ablation tables. The optional MATLAB-native lift check
is provided but has not been executed.
