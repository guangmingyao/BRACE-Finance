# Verification performed while assembling the GitHub package

- 3 public tests (payoff and covariance definitions, exact initial trace and vanilla recovery, same-objective global control).
- 123 original numerical unit tests.
- Independent reconstructed trajectories and metrics: 118 Stage15 ablations and 9 direct records; 144 Stage17 resolution trajectories and 63 serial comparison records. The Stage17 cumulative hash check was deliberately excluded because the repository is a focused release with a new manifest, not the original cumulative archive.
- 30 Stage20 validations with all five deterministic slices; independent analytic checks and 12 reference subset checks.
- 78 Stage22 records with independent refits of 18 BRACE and 18 total-degree polynomial fits.
- 90 regenerated Stage18 trajectories, verified against stored predictions/references, correct maturity trace, time continuity and same-objective inequality. All 48 printed 100D spread method/seed errors match the regenerated evaluations within original rounding.
- 36 freshly executed serial Stage18 direct/PDE control records, independently checked against the regenerated references. Not substituted for the historical printed timings.
- An actual test of the paper-numbered ablation CLI in an isolated output directory.
- Public CSV mappings checked for every example.

These tests validate the coded numerical experiments and the reproduction package; they do not establish unconditional PDE convergence, global arbitrage freedom, or runtime superiority.
