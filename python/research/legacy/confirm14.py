"""Fresh 100D confirmation of adaptive versus transported tests with exactly
the same adaptive basis and 1024-row residual objective."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import argparse
from pathlib import Path
import numpy as np
import run_stage14 as r
from design14 import design14
from models import Model
from sampling5 import sample
from verify_results11 import raw
from run_stage6 import timed
def confirmation_design(P,seed,ix):
    z,ib,inn,logs,sel,pet=design14(P,seed,ix)
    X,V,L,g,cost=z['adaptive']
    t=sample(P,256,seed+1335000,'transport')[0]
    (v,l),extra=timed(raw,P,t,ix)
    z['transport']=(np.vstack((X[:768],t)),np.vstack((V[:768],v)),np.vstack((L[:768],l)),
        np.r_[g[:768],np.full(256,3,int)],cost+extra)
    return z,ib,inn,logs,sel,pet
def main():
    a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,nargs='+',default=[944,1044,1144]);a.add_argument('--output',type=Path,default=Path('stage14_results/confirmation'));p=a.parse_args();p.output.mkdir(parents=True,exist_ok=True)
    r.MODES={'adaptive':['free','gate'],'transport':['free','gate']};r.design14=confirmation_design
    for seed in p.seeds:r.study(Model('F5',100),seed,p.output)
if __name__=='__main__':main()
