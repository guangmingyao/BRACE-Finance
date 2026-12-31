"""Extract original Stage18 evidence from the author's complete Stage19 archive.

Only the Stage18 result subtree is read; its original ZIP path and naming are
retained under a new destination. This never overwrites packaged replay data.
"""
import argparse,zipfile,shutil
from pathlib import Path,PurePosixPath
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('zip',type=Path);p.add_argument('--output',type=Path,default=Path('runs/original_stage19'))
    a=p.parse_args();out=a.output.resolve()
    if out.exists():p.error('choose a new output directory')
    with zipfile.ZipFile(a.zip) as z:
        entries=[]
        for info in z.infolist():
            parts=PurePosixPath(info.filename).parts
            if 'stage18_results' in parts and not info.is_dir():
                rest=parts[parts.index('stage18_results'):]
                if any(x in ('..','/','.') for x in rest):raise ValueError('unsafe path')
                entries.append((info,rest))
        if not entries:p.error('no Stage18 result subtree found')
        for info,rest in entries:
            target=out.joinpath(*rest)
            if not target.resolve().is_relative_to(out):raise ValueError('unsafe path')
            target.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as source,target.open('wb') as dest:shutil.copyfileobj(source,dest)
    print(f'Imported {len(entries)} original archived files into {out}. ZIP CRC checked during extraction.')
if __name__=='__main__':main()
