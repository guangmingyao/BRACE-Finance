"""Run the frozen BRACE-Finance Stage 18 validation at 500D.

Usage: python run_500d.py /path/to/BRACE-Finance --seed 31021 --out new_run
Original archived source and data are not modified.
"""
import argparse, os, sys
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('repository',type=Path)
p.add_argument('--seed',type=int,choices=[31021,31031,31041],required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
legacy=a.repository.resolve()/'research'/'legacy'
sys.path.insert(0,str(legacy))
out=a.out.resolve()
out.mkdir(parents=True,exist_ok=True)
stem=f'F3_d500_{a.seed}'
if any(out.glob(stem+'_*')):
    p.error('output already contains records for this seed')
os.chdir(legacy)
from models import Model
import run_stage18 as s
original=s.ref_grid
def ref_grid(P,x,seed,power):
    print('Reference: 65536 points x 8 scrambles; states',len(x),flush=True)
    return original(P,x,seed,16)
s.ref_grid=ref_grid
s.study(Model('F3',500),a.seed,out)
