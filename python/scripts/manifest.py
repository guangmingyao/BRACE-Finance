"""Generate or check a manifest of exact repository release files."""
import argparse,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1]
M=R/'MANIFEST.sha256'
SKIP={'__pycache__','.git','.venv','runs','generated','.pytest_cache'}
def files():
    for p in sorted(R.rglob('*')):
        if p.is_file() and p!=M and not any(x in SKIP for x in p.relative_to(R).parts):
            yield p
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write',action='store_true');a=p.parse_args()
    if a.write:
        M.write_text(''.join(digest(f)+'  '+f.relative_to(R).as_posix()+'\n' for f in files()),encoding='utf-8')
    else:
        count=0
        for line in M.read_text(encoding='utf-8').splitlines():
            h,n=line.split('  ',1);f=R/n
            if not f.exists() or digest(f)!=h:raise RuntimeError(f'Checksum mismatch: {n}')
            count+=1
        print(f'Verified {count} release file hashes.')
if __name__=='__main__':main()
