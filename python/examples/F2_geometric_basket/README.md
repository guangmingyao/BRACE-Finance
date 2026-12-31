# F2: Geometric basket call

Exact geometric-basket solution, full correlated operator; 8D and 100D validation. A low-dimensional intrinsic payoff is an analytical control.

**Legacy case ID:** F2. The public case naming follows the current manuscript.

- [Solution figure](../../paper/figures/F2_solution.pdf)
- [Result CSVs](results/)
- [Definitions](../../docs/benchmarks.md)
- [Protocol and metrics](../../docs/reproduction.md)

From the repository root, a representative numerical reproduction is:

```bash
python scripts/reproduce.py F2 validation --dimension 100 --seed 31021
```

The result tables preserve all separate seed cohorts used for this example. Published rounded Stage18 summaries and newly regenerated Stage18 outputs have distinct provenance and must not be pooled. Consult the CSV source and legacy case columns for the corresponding raw files under `research/`.
