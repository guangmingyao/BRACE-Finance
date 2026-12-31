"""Run additional F1--F3 regression checks with the frozen Stage 18 routine.
Usage: python run_stage20_validation.py --base /path/to/BRACE_Finance_stage19 F3 100 31021
"""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import argparse,json,sys
root=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('case');p.add_argument('dimension',type=int);p.add_argument('seed',type=int);arg=p.parse_args()
protocol=json.loads((root/'protocol20.json').read_text())
assert [arg.case,arg.dimension] in protocol['cases'] and arg.seed in protocol['seeds']
base=arg.base.resolve();sys.path.insert(0,str(base));os.chdir(base)
from run_stage18 import study
from models import Model
out=root/'stage20_results'/'records';out.mkdir(parents=True,exist_ok=True)
study(Model(arg.case,arg.dimension),arg.seed,out)
