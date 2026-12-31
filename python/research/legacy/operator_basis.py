"""Stage 4: local generator-informed payoff smoothing.
Jets carry value, x-gradient, and A action (without discounting).
Exact analytic composition/product rules, no numerical differentiation
and no option-price/reference evaluations in the basis.
"""
import numpy as np
from scipy.special import ndtr, logsumexp
from dataclasses import dataclass
from payoff_probe import WIDTHS, MAX_TEMPERATURES

# Fixed before solving the stage-4 probe.
SCALES=(.001,.004,.016,.064,.25,1.)
EPS=(.0025,.01,.04)

@dataclass
class Jet:
    v: np.ndarray
    g: np.ndarray
    a: np.ndarray
    C: np.ndarray
    def __add__(self, y):
        if isinstance(y,Jet): return Jet(self.v+y.v,self.g+y.g,self.a+y.a,self.C)
        return Jet(self.v+y,self.g,self.a,self.C)
    __radd__=__add__
    def __neg__(self): return self*(-1.)
    def __sub__(self,y): return self+(-y)
    def __mul__(self,y):
        if isinstance(y,Jet):
            q=np.einsum('ni,ij,nj->n',self.g,self.C,y.g,optimize=True)
            return Jet(self.v*y.v,self.g*y.v[:,None]+y.g*self.v[:,None],
                       self.a*y.v+y.a*self.v+q,self.C)
        return Jet(self.v*y,self.g*y,self.a*y,self.C)
    __rmul__=__mul__
    def unary(self,v,d1,d2):
        q=np.einsum('ni,ij,nj->n',self.g,self.C,self.g,optimize=True)
        return Jet(v,self.g*d1[:,None],d1*self.a+.5*d2*q,self.C)
    def sqrt(self):
        v=np.sqrt(self.v)
        return self.unary(v,.5/v,-.25/v**3)
    def inv(self): return self.unary(1/self.v,-1/self.v**2,2/self.v**3)
    def __truediv__(self,y): return self*y.inv() if isinstance(y,Jet) else self*(1/y)

def const(P,n,c):
    return Jet(np.full(n,c,dtype=float),np.zeros((n,P.d)),np.zeros(n),P.C)

def sum_jets(items):
    it=iter(items);z=next(it)
    for y in it:z=z+y
    return z

def weighted_vec(P,x,weights):
    """Jets for a_i=w_i exp(x_i) as a vector; shape (N,d,d)."""
    v=np.exp(x)*weights
    grad=v[:,:,None]*np.eye(P.d)[None,:,:]
    a=v*(P.r-P.div)
    return v,grad,a

def quadratic_jet(P,v,g,a,M):
    """Jet for v^T M v, symmetric constant M. g[n,i,j]=d_j v_i."""
    Mv=v@M
    q=np.sum(v*Mv,axis=1)
    dq=2*np.einsum('ni,nij->nj',Mv,g,optimize=True)
    # Product rule: A(v^T M v)=2 (Mv) dot A(v)+sum_ij Mij Gamma(vi,vj).
    # Evaluate contraction without storing four-dimensional tensors.
    MG=np.einsum('ij,njk->nik',M,g,optimize=True)
    GC=g@P.C
    aq=2*np.sum(Mv*a,axis=1)+np.sum(MG*GC,axis=(1,2))
    return Jet(q,dq,aq,P.C)

def geometry(P,x,theta=None):
    """g, B=A g, Q=Gamma(g,g), each with consistent analytic A action."""
    n,d=x.shape
    if P.case in ('F1','F2'):
        e=np.exp(x@P.w);ve=P.w@P.C@P.w;k=P.w@P.b+.5*ve
        s=Jet(e,e[:,None]*P.w,k*e,P.C)
        return s-P.strike,k*s,ve*(s*s)
    if P.case in ('F3','F5'):
        w=P.w if P.case=='F3' else P.signed_w
        v=np.exp(x)*w;k=P.r-P.div
        g=Jet(v.sum(1)-P.strike,v,v@k,P.C)
        B=Jet(v@k,v*k,v@(k*k),P.C)
        Cv=v@P.C
        Q=Jet(np.sum(v*Cv,1),2*v*Cv,
              2*np.sum(v*Cv*k,1)+np.einsum('ni,ij,nj->n',v,P.C*P.C,v,optimize=True),P.C)
        return g,B,Q
    # F4: smooth maximum in asset prices, identical to Stage 1.
    # a=softmax(s/theta); v=a*s. Use exact composition rules for a,
    # then form B and Q as explicit expressions in a and s.
    s=np.exp(x);cdiag=np.diag(P.C);k=P.r-P.div
    alpha=np.exp(s/theta-logsumexp(s/theta,axis=1)[:,None])
    v=alpha*s
    Qv=np.einsum('ni,ij,nj->n',v,P.C,v,optimize=True)
    Bv=v@k+.5*((alpha*s*s)@cdiag-Qv)/theta
    g=Jet(theta*logsumexp(s/theta,axis=1)-P.strike,v,Bv,P.C)
    # alpha_i=exp((s_i - g - K)/theta)
    # d log alpha_i=(s_i e_i-v)/theta.
    # A alpha_i = alpha_i[A log alpha_i+0.5 Gamma(log alpha_i)].
    D=(s[:,:,None]*np.eye(d)[None,:,:]-v[:,None,:])/theta
    Ag=(s*k-Bv[:,None])/theta
    Ga=np.sum((D@P.C)*D,axis=2)
    da=alpha[:,:,None]*D
    Aa=alpha*(Ag+.5*Ga)
    dv=da*s[:,:,None]+v[:,:,None]*np.eye(d)[None,:,:]
    Av=Aa*s+alpha*s*k+np.diagonal(da@P.C,axis1=1,axis2=2)*s
    Q=quadratic_jet(P,v,dv,Av,P.C)
    # k dot v; sum_i Cii alpha_i s_i^2 = sum Cii v_i s_i.
    kV=Jet(v@k,np.einsum('i,nij->nj',k,dv),Av@k,P.C)
    vs=v*s
    d_vs=dv*s[:,:,None]+vs[:,:,None]*np.eye(d)[None,:,:]
    A_vs=Av*s+vs*k+np.diagonal(dv@P.C,axis1=1,axis2=2)*s
    h=Jet(vs@cdiag,np.einsum('i,nij->nj',cdiag,d_vs),A_vs@cdiag,P.C)
    B=kV+(h-Q)*(.5/theta)
    return g,B,Q

def H(g,s):
    """H(g,s)=E[(g+sZ)+]; positive s may be a Jet.
    Partial derivatives H_g=Phi(z), H_s=phi(z);
    H_gg=phi(z)/s, H_gs=-z phi(z)/s, H_ss=z^2 phi(z)/s.
    """
    if not isinstance(s,Jet):
        s=Jet(np.full_like(g.v,s),np.zeros_like(g.g),np.zeros_like(g.a),g.C)
    z=g.v/s.v; pdf=np.exp(-.5*z*z)/np.sqrt(2*np.pi); cdf=ndtr(z)
    diff=g.g-z[:,None]*s.g
    gamma=np.sum((diff@g.C)*diff,axis=1)
    return Jet(g.v*cdf+s.v*pdf,g.g*cdf[:,None]+s.g*pdf[:,None],
               cdf*g.a+pdf*s.a+.5*(pdf/s.v)*gamma,g.C)

def Phi(g,e):
    z=g.v/e; pdf=np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    return g.unary(ndtr(z),pdf/e,-z*pdf/e**2)

def HD2(g,e):
    z=g.v/e; pdf=np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    return g.unary(pdf/e,-z*pdf/e**2,(z*z-1)*pdf/e**3)

def _bank(P,x,kind):
    out=[const(P,len(x),1.)]; labels=['1']
    for theta in (MAX_TEMPERATURES if P.case=='F4' else (None,)):
        g,B,Q=geometry(P,x,theta)
        tag='' if theta is None else f'theta={theta}:'
        out.append(g);labels.append(tag+'g')
        for e in WIDTHS:
            out.append(H(g,e));labels.append(tag+f'H({e})')
        if kind in ('weighted','union'):
            # Individual contributions to the generator action,
            # including their exact differential actions.
            for e in WIDTHS:
                out.extend((B*Phi(g,e),.5*Q*HD2(g,e)))
                labels.extend((tag+f'B*H_g({e})',tag+f'Q*H_gg({e})/2'))
        if kind in ('adaptive','union'):
            for s in SCALES:
                for e in EPS:
                    out.append(H(g+B*s,(Q*s+e**2).sqrt()))
                    labels.append(tag+f'local(s={s},eps={e})')
    return np.column_stack([j.v for j in out]),np.column_stack([P.r*j.v-j.a for j in out]),labels

def operator_bank(P,x,kind='adaptive',chunk=256):
    if kind not in ('payoff','weighted','adaptive','union'):raise ValueError(kind)
    # Chunk derivative arrays for bounded memory, even for max option.
    data=[_bank(P,x[j:j+chunk],kind) for j in range(0,len(x),chunk)]
    return np.vstack([r[0] for r in data]),np.vstack([r[1] for r in data]),data[0][2]
