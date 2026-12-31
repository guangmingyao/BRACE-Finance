"""Continuous piecewise-polynomial *global* strong residual LS, no price data.

Slab endpoint values a,b and p-1 bubbles are just a change of coordinates
in the existing continuous time-polynomial trial space. All QR elimination
is on square-root residual matrices, not normal equations.
"""
import numpy as np
from scipy import linalg as la
from scipy.special import roots_legendre
from paper1_core import time_basis

class Global18:
    def __init__(self,V,L,w,mesh,p=6):
        self.mesh=np.asarray(mesh); self.p=p;self.r=V.shape[1]
        self.sw=np.sqrt(w/len(w))
        self.Q,R=la.qr(np.column_stack((V,L))*self.sw[:,None],mode='economic')
        self.A,self.B=R[:,:self.r],R[:,self.r:]
        z,wt=roots_legendre(max(12,2*p+2));self.q=(z+1)/2;self.wt=wt/2
        self.T,self.D=time_basis(self.q,p);self.end=time_basis(np.array([1.]),p)[0][0]
        self.cache={}
        for dt in np.diff(mesh):
            key=round(dt,15)
            if key in self.cache:continue
            # z(s)=(1-s)a+s b+sum_{k>=2} bubble_k(s)c_k.
            H=self.T[:,1:]-self.q[:,None]*self.end[None,1:]
            dH=self.D[:,1:]-self.end[None,1:]
            wq=np.sqrt(dt*self.wt[:,None])
            def mat(t,d):return np.kron(wq*d/dt,self.A)+np.kron(wq*t,self.B)
            bubble=mat(H,dH);left=mat(1-self.q[:,None],-np.ones((len(self.q),1)))
            right=mat(self.q[:,None],np.ones((len(self.q),1)))
            n=bubble.shape[1]
            # Normalize bubble columns for QR. Full-column QR of combined
            # matrix keeps an orthogonal complement to the eliminated bubbles.
            scale=la.norm(bubble,axis=0)
            if np.any(scale<=1e-30):raise la.LinAlgError('zero bubble column')
            M=np.column_stack((bubble/scale,left,right))
            Q,R=la.qr(M,mode='economic')
            if n and np.min(abs(np.diag(R[:n,:n])))<1e-12*np.max(abs(np.diag(R[:n,:n]))):
                raise la.LinAlgError('unresolved bubble QR')
            self.cache[key]=(Q,R,n,scale)

    def solve(self,forcing):
        r,p=self.r,self.p;J=len(self.mesh)-1
        steps=[];records=[];prev=None;prev_rhs=None
        for j,dt in enumerate(np.diff(self.mesh)):
            Q,R,n,scale=self.cache[round(dt,15)]
            rhs=(np.sqrt(dt*self.wt[:,None])*forcing[j].T).ravel()
            c=Q.T@rhs
            left,right=R[n:,n:n+r],R[n:,n+r:n+2*r]
            f=c[n:]
            records.append((R,n,scale,c))
            if j==0:
                qr,tri=la.qr(right,mode='economic');prev=tri;prev_rhs=qr.T@f
            else:
                M=np.block([[prev,np.zeros((r,r))],[left,right]])
                qr,tri=la.qr(M,mode='economic');cx=qr.T@np.r_[prev_rhs,f]
                # Eliminate endpoint j; store equation for reverse sweep.
                steps.append((tri[:r,:r],tri[:r,r:],cx[:r]))
                prev=tri[r:,r:];prev_rhs=cx[r:]
        a=np.zeros((J+1,r))
        a[J]=la.solve_triangular(prev,prev_rhs)
        for j in range(J-1,0,-1):
            U,N,f=steps[j-1];a[j]=la.solve_triangular(U,f-N@a[j+1])
        coefficients=np.empty((J,r,p))
        for j,(R,n,scale,c) in enumerate(records):
            b=la.solve_triangular(R[:n,:n],c[:n]-R[:n,n:]@np.r_[a[j],a[j+1]])/scale if n else np.empty(0)
            b=b.reshape(p-1,r).T
            coefficients[j,:,1:]=b
            coefficients[j,:,0]=(a[j+1]-a[j]-b@self.end[1:])/self.end[0]
        return a[:-1],coefficients
