"""Verify every inherited file, including the exact old README under new name."""
import hashlib,json
from pathlib import Path
base=Path(__file__).resolve().parent
manifest=json.loads((base/'stage5_manifest.json').read_text())
for name,want in manifest.items():
    p=base/('README_stage5.md' if name=='README.md' else name)
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want:
        raise SystemExit('Inherited file missing or modified: '+name)
print(f'All {len(manifest)} inherited Stage 5 files verified byte-identical.')
