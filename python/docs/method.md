# Method-to-code guide

The manuscript is organized around the following components, not a succession of stage-specific solvers.

| Manuscript topic | Implementation in `research/legacy/` |
|---|---|
| Governing pricing model, normalized payoff, analytical controls | `models.py`, `references.py` |
| Local diffusion lifting and analytic source action, F1–F4 | `lift8.py` and the lift constructors in `run_stage13.py` |
| Switching-aware F5 maximum lift and cached forcing | `maxlift9.py`, `max8.py`, `source12.py`, `run_stage13.py` |
| Working bank, analytic operator derivatives, moment/cumulant features | `moment_basis.py`, `grouped7.py`, `operator_basis.py`, and `raw` in `verify_results11.py` |
| Repeated payoff and source shifted actions, graph compression, marginal enrichments | `run_stage15.py:basis15`, `run_stage17.py:action_union/compressed` |
| Continuous space–time slab residual LS | `recover12.py:Recovery12`, `paper1_core.py:time_basis`, `run_stage15.py:free_trajectory` |
| Same-objective global control and algebraic propagation | `global18.py`, `stability18.py`, `run_stage18.py` |
| Whole-space residual sampling | `sampling5.py`, `run_stage18.py:training` |
| Reference solutions, projection/recovery decomposition and selected Greeks | `collective7.py`, `max8.py`, `run_stage13.py:project_metrics`, `run_stage6.py:evaluate`, Greek modules/study scripts |
| Fair direct integration comparison | `compare_stage17.py`, `serial18.py` |
| Independent polynomial PDE comparison and repeated queries | `../comparisons/experiment22.py` |

The frozen full bank uses a 36-direction action cap, 1024 basis and residual samples, degree-six time polynomials, 14-point Gauss–Legendre time quadrature, and 60 graded time slabs for the baseline. Payoff and forcing data undergo three and two repeated scaled numerical shifted inverse actions, respectively. The actions are sampled least-squares approximations in a working bank, not exact continuum inverse applications. Fifth-order cumulants are optional enrichment columns for weighted baskets; not a claimed convergent expansion for every payoff or covariance.

The fitted time trajectory has zero correction at maturity and is continuous across slab interfaces. The transport control changes the final 256 recovery rows, not the spatial basis or the target PDE. The global diagnostic solves the same least-squares objective with continuous traces coupled across all slabs. A smaller fitted objective does not guarantee smaller independent pricing error.

## Diagnostics

The paper distinguishes held-out price RMS, independent reference uncertainty, spatial projection error, and recovery gap. The orthogonal-residual decomposition is evaluated on held-out reference prices, never used to choose a fitted basis. The recovery gap includes sampling and representation of the fitted coefficients, not merely the temporal discretization error. The estimates for true, continuous whole-space residuals are not certificates for finite sample measurements. Sensitivities and sampled bounds are stress checks, not global arbitrage guarantees.
