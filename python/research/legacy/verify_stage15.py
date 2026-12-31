"""Verify every member of the immutable Stage 15 source archive."""
import json,hashlib
from pathlib import Path
def main():
 root=Path(__file__).resolve().parent
 m=json.loads((root/'stage15_manifest.json').read_text())
 for name,digest in m['files'].items():
  p=root/name
  assert p.exists() and hashlib.file_digest(p.open('rb'),'sha256').hexdigest()==digest,name
 print(f"Verified {len(m['files'])} byte-identical Stage 15 members, including unchanged F1–F5 models.")
if __name__=='__main__':main()
