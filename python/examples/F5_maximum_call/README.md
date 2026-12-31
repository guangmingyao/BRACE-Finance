# F5: Maximum call with switching interfaces

Specialized switching-aware lift, 8D paired and refinement experiments, Greeks and lower-bound stress checks. Dedicated conditional quadrature is faster and more accurate for the tested price-only workload.

**Legacy case ID:** F4. The public case naming follows the current manuscript.

- [Solution figure](../../paper/figures/F5_solution.pdf)
- [Result CSVs](results/)
- [Definitions](../../docs/benchmarks.md)
- [Protocol and metrics](../../docs/reproduction.md)

From the repository root, a representative numerical reproduction is:

```bash
python scripts/reproduce.py F5 resolution --dimension 8 --seed 644
```

The result tables preserve all separate seed cohorts used for this example. Published rounded Stage18 summaries and newly regenerated Stage18 outputs have distinct provenance and must not be pooled. Consult the CSV source and legacy case columns for the corresponding raw files under `research/`.
