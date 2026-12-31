# Data provenance and scope

This repository preserves the numerical evidence needed to examine the current five-example manuscript and execute its core studies. Solver and model source from the cumulative project are retained, including the Stage18 global recovery and perturbation diagnostics. Case numbers in archival source, historical CSVs and NPZ stems are unchanged. Public case numbering is applied only at the interface and in derived per-example exports.

Original archived data retained:
- Stage15 matched component studies, regression and independent confirmation (all 18 trials, 118 fitted trajectories); related Greek records and Stage14 prerequisite references, fits and predictions needed by the selected studies.
- Stage17 resolution and matched serial comparison files (12 trials, 144 trajectories, 63 direct/PDE cost records), along with recorded stability diagnostics.
- Stage20 independent validations (15 trials, 30 trajectories), independent references, all five deterministic price-slice datasets and original vector solution figures.
- Stage22 comparison and repeated-query data (9 paired trials, 78 cumulative records), exact polynomial comparator and RQMC scripts, environment data and archival tables.
- Stage18 manuscript table fragments, including the six individual 100D signed-spread seeds, median and worst accuracy and gain summaries, absolute near-maturity diagnostics, and the original printed serial cost table.

Stage18 raw numerical results in `research/legacy/stage18_results/records` were **regenerated** from the recovered original solver and original prescribed seeds, not presented as bytes copied from the prior cumulative archive. All 90 fits in 15 trials were regenerated. The six-seed 100D signed-spread pricing errors agree with each corresponding originally printed three-significant-digit value. The regenerated data are explicitly labeled in the public CSVs and must not be substituted for the original measured serial times. The paper-numbered same-objective figure was generated from these records and the original version is kept in `paper/archival_figures`. Other output figures are archived numerical plots.

The full cumulative Stage19 package is much larger than this release; obsolete earlier-stage exploratory output not needed for the selected manuscript results is not duplicated. The complete original Stage18 serial raw timing archive was not retrievable during packaging, so the original printed figures are provided with provenance, the unchanged serial experiment driver is included, and all 36 serial records were regenerated and are separately identified as fresh measurements. To recover the historic raw files from the author's existing full Stage19 package, run

```bash
python scripts/import_stage19.py /path/to/BRACE_Finance_stage19.zip
```

This copies the original Stage18 results into a new directory, with ZIP CRC checks, without overwriting replayed data. The old cumulative manifests are historical, covering a larger set of files; they must not be interpreted as checksums for this trimmed release. The package has a new `MANIFEST.sha256` covering its actual files.

The manuscript's final edited LaTeX has not been supplied as a single final source file in this request. Historical paper fragments and Stage20 reproduction resources are included for provenance, but do not constitute a final manuscript. Figures and result CSVs are organized to link into the revised paper. The repository has not been published; no DOI or license has been chosen on the author's behalf.

The consolidated update also includes the original-driver 500D F3 references and six trajectories, the independently timed nine dimension-scaling trials, fixed-space F1 temporal trajectories, and new matched 8D F3 financial-parameter variants. These data were not part of the earlier manuscript archive. Their protocols and per-trial provenance are documented separately.

### Combined submission repository
The former Python root is now `python/`. The standardized serial timing
audit and its original environment, scripts, predictions and timings,
together with the co-author-revised snapshot of 35 tables and
12 figures, have been added without changing the solver. The companion
native MATLAB source, fixtures and public CSV/MAT exports are in
`../matlab/`. The actual final submitted manuscript, including any
subsequent manual edits, was not available separately. MATLAB execution
remains unverified. The Python archive is the source of all reported
simulation results.

The lift-only study evaluates the unchanged lift on 30 archived trials (ordinary and narrow grids, five positive times). It also recomputes all 63 primary spread ablation errors used to report medians and worst cases. No fitting or reference generation is repeated. Historical full manuscript drafts and internal editorial material are omitted; numerical evidence is retained. Machine-specific library installation paths in environment metadata are abbreviated to library filenames; hardware, dependency versions and time records are unchanged.
