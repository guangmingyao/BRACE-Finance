# Independent baseline and visualization validation

The archived validation study includes 15 original paired trials (30 fitted surfaces), exact or independently integrated reference price arrays, prediction and coefficient arrays, and five deterministic solution slices. See protocol20.json and the numerical drivers in this directory. The independent 500D arithmetic basket trials are in ../numerical_analysis/validation500/.

Run from the Python repository root with the dependencies installed:

```bash
python scripts/verify_data.py
python scripts/reproduce.py F3 validation --dimension 100 --seed 31021
```

The legacy drivers can also be replayed in a disposable working copy. Do not overwrite the archived data. The current table and figure evidence is in ../../paper/manuscript_evidence/.
