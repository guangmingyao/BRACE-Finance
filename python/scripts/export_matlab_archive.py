"""Export archived public CSV results and standardized query arrays to MATLAB."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from scipy.io import savemat,loadmat
P=Path(__file__).resolve().parents[1]
M=P.parent/'matlab/benchmarks'
T=P/'research/standardized_timing'
D=P/'paper/manuscript_evidence/derived'
for f in (P/'examples').glob('*/results/*.csv'):
    dest=M/'python_archive'/f.parent.parent.name/f.name
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
    assert dest.read_bytes()==f.read_bytes()
out=M/'standardized_timing';out.mkdir(exist_ok=True)
for name,path in [('records.csv',T/'results/records.csv'),('summary.csv',T/'summaries/summary.csv'),('environment.json',T/'results/environment.json')]:
    shutil.copyfile(path,out/name)
records=pd.read_csv(T/'results/records.csv')
for f in sorted((T/'results').glob('*_prices.npz')):
    case,d,seed,_=f.stem.split('_')
    group=records[(records.benchmark==case)&(records.dimension==int(d[1:]))&(records.seed==int(seed))]
    with np.load(f,allow_pickle=False) as z:
        names=list(group.method)
        data=dict(x=z['x'],t=z['t'],Y=z['Y'],U=z['U'],method_names=np.array(names,dtype=object),predictions=np.stack([z[n] for n in names],axis=2))
        dest=out/(f.stem+'.mat');savemat(dest,data,do_compression=True)
        a=loadmat(dest)
        for k in ('x','Y','U','predictions'):np.testing.assert_array_equal(a[k],data[k])
        np.testing.assert_array_equal(a['t'].ravel(),data['t'].ravel())
for f in D.glob('*.csv'):
    dest=M/'derived'/f.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(f,dest)
print(f'PASS: {len(list(out.glob("*.mat")))} MATLAB query files round-trip exactly; all public CSV exports copied.')
