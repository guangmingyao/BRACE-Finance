"""Graph-norm diagnostic for the failed split-band experiment."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,csv,numpy as np
from switch_basis import switch_bank
from models import Model,states
p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,default=Path('results/switch_norm_audit.csv'))
a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
P=Model('F4',8)
V,L,k=switch_bank(P,states(8,4096,42));A,B,_=switch_bank(P,states(8,256,100042))
n=np.sqrt(np.mean(V*V+.03**2*L*L,0));m=np.sqrt(np.mean(A*A+.03**2*B*B,0))
with a.output.open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['column','train_graph_rms','heldout_graph_rms','ratio'])
 for k1,b,c in zip(k,n,m):w.writerow([k1,b,c,c/max(b,1e-300)])
print('train graph norm range:',n.min(),n.max(),'max heldout/train ratio:',max(m/np.maximum(n,1e-300)))
