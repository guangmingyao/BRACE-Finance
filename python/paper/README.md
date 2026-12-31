# Manuscript figure and numerical evidence index

This directory is a companion to the author's separately maintained, revised manuscript, not an alternative manuscript draft. The public examples and figure filenames follow the new F4/F5 numbering. Use the per-example results and captions in the current edited text.

| Example | Public vector figure | Original Stage20 figure file |
|---|---|---|
| F1 | `figures/F1_solution.pdf` | solution_F1_20.pdf |
| F2 | `figures/F2_solution.pdf` | solution_F2_20.pdf |
| F3 | `figures/F3_solution.pdf` | solution_F3_20.pdf |
| F4 signed spread | `figures/F4_solution.pdf` | solution_F5_20.pdf |
| F5 maximum | `figures/F5_solution.pdf` | solution_F4_20.pdf |

The five solution figures are unchanged numerical plots with paper-numbered filenames. The original figure arrays are in `research/validation/stage20_results/visualization`. F1 displays a space–time solution; the other cases display a deterministic two-dimensional slice. They are not the random-state RMS grid.

Other plots: `stability17.pdf` is the historical refinement diagnostic, `fresh18.pdf` the six-seed spread study, `objective18.pdf` the same-objective comparison, `cost_comparison.pdf` the later polynomial/direct comparison, and `reuse22.pdf` the repeated batch comparison. The original objective figure, whose legend predates the F4/F5 exchange, is archived separately; the paper-numbered replacement is generated from the numerical replay when all required inputs are present.

The original editable table fragments and bibliography are in `legacy_table_fragments/` and retain legacy F4/F5 case identifiers. They are **archival source**, not copy-and-paste replacements for the renamed paper. Use the public CSVs instead, preserving each cohort's definition and rounding. Table numbers may evolve during manuscript editing, so the index uses topics rather than fixed table numbers.

| Manuscript study | CSV names within each applicable example |
|---|---|
| Main errors, rank, independent validation | ablation_summary, independent_validation_summary |
| Ablations and component contributions | ablation_trials, paired_summary, paired_trials |
| Projection and recovery | ablation_summary, independent_validation_summary, resolution_summary |
| Spatial and temporal resolution | resolution_trials, resolution_summary |
| Sensitivities and payoff-bound stress checks | greek_trials, greek_summary, ablation_trials |
| Same-space sequential versus global | published_recovery_comparison, stability_replay_trials |
| Six-seed spread and near-maturity results | published_six_seed_errors, published_refinement_summary, published_near_maturity |
| Stability gain diagnostics | homogeneous_propagation, published_stability_gains, stability_replay_gains |
| Direct cost comparison | serial_cost_trials, serial_cost_summary, published_serial_cost, serial_replay_summary |
| Polynomial comparators, repeated query | comparison_trials, comparison_summary |

Each CSV includes a `source` field identifying its original cohort or regenerated data, and `legacy_case` to link it unambiguously to original arrays. The published numeric snapshots preserve the printed three-significant-digit precision.

New manuscript-ready fragments are located in `extensions/` (500D validation,
serial scaling, fixed-space temporal refinement and F3 parameter robustness).
Use them within Examples 1 and 3; no separate numerical-method section is required.
