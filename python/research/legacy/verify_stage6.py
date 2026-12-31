"""Verify every original Stage 6 archive member (README renamed only)."""
from pathlib import Path
import hashlib,json
base=Path(__file__).resolve().parent
m=json.loads((base/'stage6_manifest.json').read_text())
for p,v in m.items():
 q=base/('README_stage6.md' if p=='README.md' else p)
 if not q.exists() or hashlib.sha256(q.read_bytes()).hexdigest()!=v:raise SystemExit('Stage 6 file altered: '+p)
print(f'All {len(m)} inherited Stage 6 files verified byte-identical.')
