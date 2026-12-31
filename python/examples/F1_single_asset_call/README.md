# F1: 1D single-asset European call

Analytical Black–Scholes reference; regression checks; independent validation at 1D.

**Legacy case ID:** F1. The public case naming follows the current manuscript.

- [Solution figure](../../paper/figures/F1_solution.pdf)
- [Result CSVs](results/)
- [Definitions](../../docs/benchmarks.md)
- [Protocol and metrics](../../docs/reproduction.md)

From the repository root, a representative numerical reproduction is:

```bash
python scripts/reproduce.py F1 ablation --dimension 1 --seed 644
```

The result tables preserve all separate seed cohorts used for this example. Published rounded Stage18 summaries and newly regenerated Stage18 outputs have distinct provenance and must not be pooled. Consult the CSV source and legacy case columns for the corresponding raw files under `research/`.
