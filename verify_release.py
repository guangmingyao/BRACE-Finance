"""Check the archive file inventory and contents (standard library only)."""
import argparse,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
MANIFEST=R/'MANIFEST.sha256'
SKIP={'__pycache__','.git','.venv','venv','runs','generated','matlab_results','.pytest_cache'}
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--write',action='store_true');q=a.parse_args()
    if q.write:
        files=sorted(p for p in R.rglob('*') if p.is_file() and p!=MANIFEST and not any(x in SKIP for x in p.relative_to(R).parts))
        MANIFEST.write_text(''.join(digest(p)+'  '+p.relative_to(R).as_posix()+'\n' for p in files))
    else:
        lines=MANIFEST.read_text().splitlines()
        for line in lines:
            h,s=line.split('  ',1);p=R/s
            if not p.is_file() or digest(p)!=h:raise RuntimeError('Checksum mismatch: '+s)
        print(f'PASS: {len(lines)} combined-release file checksums.')
if __name__=='__main__':main()
