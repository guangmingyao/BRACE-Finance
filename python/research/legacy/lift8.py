"""Exact-at-maturity local diffusion lifting for smooth exercise coordinates
(F1,F2,F3,F5). The normal approximation is a prescribed lift, NOT truth.
Full original generator residual is analytic with leading singular
terms cancelled algebraically. F4 maximum has switching surfaces and
is intentionally not covered by this lifting formula.
"""
import numpy as np
from scipy.special import ndtr
from operator_basis import geometry

S2PI=np.sqrt(2*np.pi)
class LocalLift:
    def __init__(self,P,x):
        if P.case=='F4':raise ValueError('max has nonsmooth switching geometry')
        self.P=P;self.x=x
        g,B,Q=geometry(P,x)
        self.g,self.B,self.Q=g.v,B.v,Q.v
        self.AB,self.AQ=B.a,Q.a
        def cov(J,K):return np.sum((J.g@P.C)*K.g,axis=1)
        self.gB=cov(g,B);self.BB=cov(B,B)
        self.gQ=cov(g,Q);self.BQ=cov(B,Q);self.QQ=cov(Q,Q)
        if np.min(self.Q)<=0:raise ValueError('positive local variance required')
    def fields(self,t):
        """Return time-dependent lift and (partial_t+L) lift. At t=0,
        provide exact payoff only; residual at the kink is undefined and
        must not be used as a PDE collocation point."""
        P=self.P;t=np.atleast_1d(t).astype(float)
        out=np.zeros((len(self.x),len(t)));res=out.copy()
        zero=t==0;idx=np.flatnonzero(~zero)
        if zero.any():out[:,zero]=P.payoff(self.x)[:,None]
        if len(idx)==0:return out,res
        tp=t[idx][None,:];g=self.g[:,None];B=self.B[:,None];Q=self.Q[:,None]
        m=g+tp*B;s=np.sqrt(tp*Q);z=m/s;phi=np.exp(-.5*z*z)/S2PI;Phi=ndtr(z)
        H=m*Phi+s*phi
        A_sigma=tp*self.AQ[:,None]/(2*s)-tp**2*self.QQ[:,None]/(8*s**3)
        Gms=tp/(2*s)*(self.gQ[:,None]+tp*self.BQ[:,None])
        Gss=tp**2/(4*s*s)*self.QQ[:,None]
        # Q/(2s) in H_t cancels Gamma(g,g)/(2s) in A H identically.
        remain=2*tp*self.gB[:,None]+tp**2*self.BB[:,None]-2*z*Gms+z*z*Gss
        R=-tp*Phi*self.AB[:,None]-phi*A_sigma-.5*phi/s*remain
        disc=np.exp(-P.r*tp);out[:,idx]=disc*H;res[:,idx]=disc*R
        return out,res
    def greeks(self,t,asset):
        """Analytic diagonal spot Delta and Gamma of the lift itself."""
        P=self.P;t=np.atleast_1d(t)[None,:];i=asset
        if np.any(t<=0):raise ValueError('positive times only')
        S=np.exp(self.x[:,i,None])
        if P.case in ('F1','F2'):
            wi=P.w[i];e=self.g+P.strike
            gi, gii=wi*e,wi*wi*e;Bi,Bii=wi*self.B,wi*wi*self.B
            Qi,Qii=2*wi*self.Q,4*wi*wi*self.Q
        else:
            w=P.w if P.case=='F3' else P.signed_w
            a=np.exp(self.x)*w;ai=a[:,i];ca=(a@P.C)[:,i]
            gi=gii=ai;Bi=Bii=(P.r-P.div[i])*ai
            Qi=2*ai*ca;Qii=Qi+2*P.C[i,i]*ai*ai
        m=self.g[:,None]+t*self.B[:,None];s=np.sqrt(t*self.Q[:,None]);z=m/s
        mi=gi[:,None]+t*Bi[:,None];mii=gii[:,None]+t*Bii[:,None]
        si=t*Qi[:,None]/(2*s);sii=t*Qii[:,None]/(2*s)-t*t*Qi[:,None]**2/(4*s**3)
        phi=np.exp(-.5*z*z)/S2PI;Phi=ndtr(z)
        d=Phi*mi+phi*si;dd=Phi*mii+phi*sii+phi/s*(mi-z*si)**2
        disc=np.exp(-P.r*t)
        return np.stack((disc*d/S,disc*(dd-d)/(S*S)),axis=-1)
