import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
import unittest
import numpy as np
from brace_finance import make_model, CONTRACTS, PAPER_TO_LEGACY, fit, legacy_modules

class PaperBenchmarks(unittest.TestCase):
    def test_all_payoffs_and_covariance(self):
        for c,(_,strike,dims) in CONTRACTS.items():
            for d in dims:
                p=make_model(c,d); self.assertEqual(p.case,PAPER_TO_LEGACY[c]); self.assertEqual(p.strike,strike)
                self.assertGreater(np.linalg.eigvalsh(p.C)[0],0.)
                s=np.linspace(.9,2.,d)[None,:]; x=np.log(s)
                if c=="F1": g=s[:,0]-strike
                elif c=="F2": g=np.exp(x.mean(axis=1))-strike
                elif c=="F3": g=s.mean(axis=1)-strike
                elif c=="F4": g=(s[:,:d//2].sum(axis=1)-s[:,d//2:].sum(axis=1))*2/d-strike
                else: g=s.max(axis=1)-strike
                np.testing.assert_allclose(p.payoff(x),np.maximum(g,0))
                np.testing.assert_allclose(p.vol,.18+.02*(np.arange(d)%8))
                np.testing.assert_allclose(p.div,.005*(np.arange(d)%5))
                np.testing.assert_allclose(p.rho,.65*np.eye(d)+.35*np.ones((d,d)))

    def test_vanilla_recovery(self):
        legacy_modules()
        from references import geometric_call
        p=make_model("F1",1); fn,r=fit("F1",1,644)
        x=np.array([[-.15],[0.],[.2]])
        t=np.array([0.,.05,.25,1.])
        y=fn(x,t); exact=np.column_stack([geometric_call(p,x,u) for u in t])
        self.assertEqual(r,39)
        np.testing.assert_allclose(y[:,0],p.payoff(x),atol=1e-12)
        self.assertLess(np.linalg.norm(y-exact)/np.linalg.norm(exact),1e-3)

    def test_global_same_space_residual(self):
        legacy_modules()
        from recover12 import Recovery12
        from global18 import Global18
        from run_stage15 import free_trajectory
        from pathlib import Path
        old=os.getcwd(); os.chdir(Path(__file__).resolve().parents[1]/"research"/"legacy")
        try: from run_stage18 import quad_resid
        finally: os.chdir(old)
        m=np.array([0.,.3,1.]); x=np.linspace(-1.,1.,32)
        A=np.column_stack([np.ones_like(x),x]); B=.4*A; w=np.ones(len(x))
        march=Recovery12(A,B,w,m,3); glob=Global18(A,B,w,m,3)
        tt=(m[:-1,None]+np.diff(m)[:,None]*march.q).ravel()
        f=np.cos(tt)[None,:]*A[:,[0]] + np.sin(tt)[None,:]*A[:,[1]]
        def project(sol):return np.array([sol.Q.T@(sol.sw[:,None]*a) for a in f.reshape(len(A),2,len(sol.q)).transpose(1,0,2)])
        a,c=free_trajectory(march,project(march)); b,d=glob.solve(project(glob))
        self.assertLessEqual(quad_resid(A,B,m,glob.q,glob.wt,b,d,f),quad_resid(A,B,m,march.q,march.wt,a,c,f)+1e-12)

if __name__=="__main__":unittest.main()
