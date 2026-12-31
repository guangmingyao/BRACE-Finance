"""Check inherited Stage 7 files against SHA256 manifest from the original archive."""
import json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
manifest=json.loads((root/'stage7_manifest.json').read_text())
for name,digest in manifest['files'].items():
    p=root/name
    if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise SystemExit(f'Inherited Stage 7 file differs: {name}')
print(f"Verified {len(manifest['files'])} inherited Stage 7 files (including unchanged benchmark definitions and recovery).")
