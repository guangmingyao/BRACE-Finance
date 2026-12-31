# F3: Arithmetic basket call

Conditional RQMC reference; 8D, 100D and 500D validation, independent Hermite-polynomial PDE comparisons in 8D.

**Legacy case ID:** F3. The public case naming follows the current manuscript.

- [Solution figure](../../paper/figures/F3_solution.pdf)
- [Result CSVs](results/)
- [Definitions](../../docs/benchmarks.md)
- [Protocol and metrics](../../docs/reproduction.md)

From the repository root, a representative numerical reproduction is:

```bash
python scripts/reproduce.py F3 comparison --dimension 8 --seed 42021
```

The result tables preserve all separate seed cohorts used for this example. Published rounded Stage18 summaries and newly regenerated Stage18 outputs have distinct provenance and must not be pooled. Consult the CSV source and legacy case columns for the corresponding raw files under `research/`.

The dimension-scaling, 500D and financial-parameter records are in `research/numerical_analysis/` and `research/robustness/`. The public result snapshots in `results/` preserve the earlier study cohorts; the new extension tables use separate filenames.
