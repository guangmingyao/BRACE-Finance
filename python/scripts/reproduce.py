"""Run case-specific numerical studies in new output directories, preserving published records."""
from pathlib import Path
import argparse,os,sys,shutil
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R))
from brace_finance import CONTRACTS,PAPER_TO_LEGACY,legacy_modules
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=CONTRACTS)
    p.add_argument('study',choices=['ablation','resolution','stability','validation','comparison','direct'])
    p.add_argument('--dimension',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--group',choices=['primary','confirmation','regression'])
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.dimension not in CONTRACTS[a.case][2]:p.error('dimension is not in the documented benchmark')
    if a.dimension==500 and (a.case!='F3' or a.study!='validation' or a.seed not in (31021,31031,31041)):
        p.error('500D is documented for F3 validation with seeds 31021, 31031, 31041 only')
    out=(a.output or R/'runs'/f'{a.case}_{a.dimension}D_{a.study}_{a.seed}').resolve()
    if out.exists():p.error(f'Output already exists: {out}')
    old=PAPER_TO_LEGACY[a.case]
    out.mkdir(parents=True)
    legacy_modules();os.chdir(R/'research/legacy')
    from models import Model
    P=Model(old,a.dimension)
    print(f'Paper case {a.case}; archival identifier {old}; output {out}',flush=True)
    if a.study in ['stability','validation']:
        import run_stage18 as driver
        if a.dimension==500:
            original=driver.ref_grid
            driver.ref_grid=lambda P,x,seed,power:original(P,x,seed,16)
        driver.study(P,a.seed,out)
    elif a.study=='comparison':
        if (a.case,a.dimension) not in [('F3',8),('F4',8),('F4',100)]:p.error('Stage22 comparison covers F3 8D, F4 8D and F4 100D')
        import experiment22 as e
        e.OUT=out;e.one(P,a.seed,3 if a.dimension==100 else 1)
    elif a.study=='ablation':
        from run_stage15 import study
        group=a.group or ('regression' if a.case in ['F1','F2','F3'] else 'confirmation' if a.dimension==100 else 'primary')
        study(P,a.seed,group,out)
    else:
        # Historical resolution/direct scripts use relative paths. Run in
        # an isolated copy so the included data and recorded timings remain immutable.
        copied=out/'legacy';shutil.copytree(R/'research/legacy',copied,ignore=shutil.ignore_patterns('__pycache__','*.log'))
        os.chdir(copied);sys.path.insert(0,str(copied))
        group=a.group or ('regression' if a.case in ['F1','F2','F3'] else 'confirmation' if a.dimension==100 else 'primary')
        if a.study=='resolution':
            from run_stage17 import study
            study(P,a.seed,group)
        else:
            from compare_stage17 import compare
            compare(P,a.seed,group)
    print('Finished. New results/timings only; original archives are unchanged.')
if __name__=='__main__':main()
