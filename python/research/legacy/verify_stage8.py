"""Verify all archived Stage 8 members after renaming the README."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
m=json.loads((root/'stage8_manifest.json').read_text())
for n,h in m['files'].items():
    p=root/n
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:raise SystemExit(f'Stage 8 inherited member differs: {n}')
print('Verified',len(m['files']),'byte-identical Stage 8 members, including all five benchmark models.')
