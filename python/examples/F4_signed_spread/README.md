# F4: Signed spread call

Independent conditional RQMC reference, 8D/50D/100D trials, fifth-order feature ablations, six-seed refinement and transport, near-maturity/Greek stress tests, direct and repeated-query comparisons.

**Legacy case ID:** F5. The public case naming follows the current manuscript.

- [Solution figure](../../paper/figures/F4_solution.pdf)
- [Result CSVs](results/)
- [Definitions](../../docs/benchmarks.md)
- [Protocol and metrics](../../docs/reproduction.md)

From the repository root, a representative numerical reproduction is:

```bash
python scripts/reproduce.py F4 stability --dimension 100 --seed 1871
```

The result tables preserve all separate seed cohorts used for this example. Published rounded Stage18 summaries and newly regenerated Stage18 outputs have distinct provenance and must not be pooled. Consult the CSV source and legacy case columns for the corresponding raw files under `research/`.
