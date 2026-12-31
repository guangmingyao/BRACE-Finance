"""Independent checks of cumulant identities, generator actions, inverse
recurrence, projection decomposition, and unchanged benchmark definitions."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import unittest,hashlib
from pathlib import Path
from itertools import product
from math import comb
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import eigh
from models import Model,states,CASES
from cumulant6 import cumulant_jet,cumulant_bank,graph_masks
from moment_basis import moments
from switch6 import switch_enrichment
from enrich6 import repeated
from recovery5 import solve
from run_stage6 import evaluate,TALL

class Stage6Tests(unittest.TestCase):
    def test_connected_graph_counts(self):
        self.assertEqual([len(graph_masks(k)[1]) for k in range(2,6)],[1,4,38,728])
    def test_exact_scalar_and_joint_cumulants(self):
        # Independent raw-moment recurrence at sufficiently large scale
        # to avoid ill-conditioned subtraction. Signed weights included.
        for case in ('F3','F5'):
            p=Model(case,4,'signed');x=states(4,8,19);t=.85
            w=p.w if case=='F3' else p.signed_w
            m=[np.ones(len(x))];ks=[np.zeros(len(x))]
            for k in range(1,6):
                idx=np.array(list(product(range(p.d),repeat=k)))
                counts=np.stack([(idx==j).sum(1) for j in range(p.d)],axis=1)
                m.append(np.exp(x@counts.T)@(np.prod(w[idx],axis=1)*np.exp(t*(counts@p.b+.5*np.sum((counts@p.C)*counts,axis=1)))))
                ks.append(m[k]-sum(comb(k-1,i-1)*ks[i]*m[k-i] for i in range(1,k)))
                if k>=2:assert_allclose(cumulant_jet(p,x,t,k).v,ks[k],rtol=2e-7,atol=2e-13)
            _,v,k3=moments(p,x,.002)
            for k,q in [(2,v),(3,k3)]:
                a=cumulant_jet(p,x,.002,k)
                for attr in ('v','g','a'):assert_allclose(getattr(a,attr),getattr(q,attr),rtol=2e-10,atol=1e-14)
    def test_feature_operator_actions(self):
        for case,make in [('F5',lambda p,x:cumulant_bank(p,x,scales=(.016,.25),eps=(.01,),mixed=True)),
                          ('F4',lambda p,x:switch_enrichment(p,x,order=20,nfactor=4))]:
            p=Model(case,4);x=states(4,8,19);v,L,_=make(p,x);eig,Q=eigh(p.C)
            def fd(h):
                a=(make(p,x+h*p.b)[0]-make(p,x-h*p.b)[0])/(2*h)
                for j in range(p.d):
                    e=h*np.sqrt(eig[j])*Q[:,j]
                    a+=.5*(make(p,x+e)[0]+make(p,x-e)[0]-2*v)/h**2
                return a
            a=(4*fd(.00025)-fd(.0005))/3
            err=np.max(np.sqrt(np.mean((p.r*v-a-L)**2,axis=0))/np.maximum(np.sqrt(np.mean(L**2,axis=0)),1e-5))
            print(case,'generator finite difference discrepancy',err)
            self.assertLess(err,2e-4)
    def test_dense_cap_dimension16(self):
        p=Model('F5',16,'ar1');x=states(16,8,21)
        v,l,labels=cumulant_bank(p,x,scales=(.016,),eps=(.01,))
        self.assertEqual(v.shape,(8,2))
        self.assertEqual(len(labels),2)
        self.assertTrue(np.isfinite(v).all() and np.isfinite(l).all())
        with self.assertRaises(ValueError):cumulant_jet(Model('F5',18),states(18,4,8),.1,5)
    def test_inverse_recurrence(self):
        x=np.linspace(-1,1,64);V=np.column_stack([np.ones(len(x)),x,x*x])
        L=V*np.array([.3,1.,2.]);h=V@np.array([1.,.4,.2])
        B,rows=repeated(V,L,np.ones(len(x)),h,V,L,h,(2.,8.),4)
        scale=np.sqrt(np.mean(h*h))
        for i,s in enumerate((2.,8.)):
            for k in range(1,5):
                expected=V@(np.array([1.,.4,.2])*(s/(s+np.array([.3,1.,2.])))**k)/scale
                assert_allclose(V@B[:,4*i+k-1],expected,atol=1e-12)
        self.assertLess(max(r['validation_defect'] for r in rows),1e-12)
    def test_projection_gap_identity(self):
        p=Model('F2',4);x=states(4,64,5);V=np.column_stack((np.ones(len(x)),x))
        Y=np.sin(x[:,0,None]+TALL);pred=V@np.ones((V.shape[1],len(TALL)))
        row=evaluate(Y,np.zeros_like(Y),pred,V,np.zeros_like(pred))
        self.assertLess(row['pythagorean_defect'],1e-12)
    def test_benchmark_hash(self):
        # Frozen Stage 5 source SHA256 stored at packaging time.
        data=(Path(__file__).parent/'stage5_model.sha256').read_text().split()[0]
        self.assertEqual(hashlib.sha256((Path(__file__).parent/'models.py').read_bytes()).hexdigest(),data)
        self.assertEqual(CASES,('F1','F2','F3','F4','F5'))
if __name__=='__main__':unittest.main(verbosity=2)
