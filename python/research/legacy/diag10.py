"""Analytic selected log-spot first/diagonal second derivatives of the
Stage 8/9 raw basis.  Column order is exactly preserved.  No reference
price data and no finite differences in this evaluator.
"""
from dataclasses import dataclass
from collections import Counter
import numpy as np
from scipy.special import ndtr,log_ndtr,roots_legendre,roots_hermitenorm,logsumexp
from grouped7 import grouping,partitions,tensor,factor_parts
from cumulant6 import connected_weights
from operator_basis import SCALES,EPS
from payoff_probe import WIDTHS,MAX_TEMPERATURES
from layer8 import SHORT_S,SHORT_E
from switch6 import SCALES6
from switch_basis import BANDS
SQ=np.sqrt(2*np.pi)

@dataclass
class D2:
    v:np.ndarray
    d:np.ndarray
    h:np.ndarray
    def const(self,a):
        return D2(np.broadcast_to(a,self.v.shape),np.zeros_like(self.d),np.zeros_like(self.h))
    def __add__(self,a):
        a=a if isinstance(a,D2) else self.const(a);return D2(self.v+a.v,self.d+a.d,self.h+a.h)
    __radd__=__add__
    def __neg__(self):return D2(-self.v,-self.d,-self.h)
    def __sub__(self,a):return self+-a
    def __rsub__(self,a):return (-self)+a
    def __mul__(self,a):
        a=a if isinstance(a,D2) else self.const(a)
        return D2(self.v*a.v,self.d*a.v[:,None]+a.d*self.v[:,None],
                  self.h*a.v[:,None]+a.h*self.v[:,None]+2*self.d*a.d)
    __rmul__=__mul__
    def unary(self,v,d1,d2):return D2(v,d1[:,None]*self.d,d1[:,None]*self.h+d2[:,None]*self.d*self.d)
    def sqrt(self):
        v=np.sqrt(self.v);return self.unary(v,.5/v,-.25/v**3)
    def inv(self):return self.unary(1/self.v,-1/self.v**2,2/self.v**3)
    def log(self):return self.unary(np.log(self.v),1/self.v,-1/self.v**2)
    def exp(self):
        v=np.exp(self.v);return self.unary(v,v,v)
    def __truediv__(self,a):return self*a.inv() if isinstance(a,D2) else self*(1./a)
    def __rtruediv__(self,a):return self.inv()*a

def constant(n,k,value):return D2(np.broadcast_to(value,(n,)),np.zeros((n,k)),np.zeros((n,k)))
def normal_pdf(z):
    q=np.exp(-.5*z.v*z.v)/SQ;return z.unary(q,-z.v*q,(z.v*z.v-1)*q)
def normal_cdf(z):
    q=np.exp(-.5*z.v*z.v)/SQ;return z.unary(ndtr(z.v),q,-z.v*q)
def H(g,s):
    s=s if isinstance(s,D2) else g.const(s);z=g.v/s.v;pdf=np.exp(-.5*z*z)/SQ;cdf=ndtr(z)
    d=g.d-z[:,None]*s.d
    return D2(g.v*cdf+s.v*pdf,cdf[:,None]*g.d+pdf[:,None]*s.d,
              cdf[:,None]*g.h+pdf[:,None]*s.h+(pdf/s.v)[:,None]*d*d)

def geo(P,x,assets,theta=None):
    n=len(x);k=len(assets);i=np.asarray(assets);S=np.exp(x)
    if P.case in ('F1','F2'):
        e=np.exp(x@P.w);b=P.w@P.b+.5*P.w@P.C@P.w;q=P.w@P.C@P.w
        X=D2(e,e[:,None]*P.w[i],e[:,None]*P.w[i]**2)
        return X-P.strike,b*X,q*X*X
    if P.case in ('F3','F5'):
        w=P.w if P.case=='F3' else P.signed_w;a=S*w;B=P.r-P.div;v=a[:,i]
        ca=(a@P.C)[:,i];dQ=2*v*ca
        return D2(a.sum(1)-P.strike,v,v), D2(a@B,v*B[i],v*B[i]),D2(np.sum(a*(a@P.C),1),dQ,dQ+2*v*v*np.diag(P.C)[i])
    # F4 smooth max. Stable shift is a row-wise constant in the algebra;
    # the log-sum-exp identity holds for any chosen shift at each x.
    shift=S.max(1);spots=[]
    for j in range(P.d):
        d=S[:,j,None]*(i==j)[None,:];spots.append(D2(S[:,j],d,d))
    e=[((u-shift)/theta).exp() for u in spots];total=sum(e);alpha=[u/total for u in e]
    g=theta*total.log()+shift-P.strike
    va=[a*s for a,s in zip(alpha,spots)]
    Q=sum(P.C[j,j]*u*u for j,u in enumerate(va))
    for j in range(P.d):
        for l in range(j):Q+=2*P.C[j,l]*va[j]*va[l]
    B=sum((P.r-P.div[j])*u for j,u in enumerate(va))+.5/theta*(sum(P.C[j,j]*a*s*s for j,(a,s) in enumerate(zip(alpha,spots)))-Q)
    return g,B,Q

def cumulants(P,x,s,assets):
    i=np.asarray(assets);w=P.w if P.case=='F3' else P.signed_w;N=len(x);K=len(i)
    if P.correlation=='ar1':
        if P.d>16:raise ValueError('AR1 dense cap')
        aa=np.exp(x+s*(P.r-P.div))*w
        out={1:D2(aa.sum(1),aa[:,i],aa[:,i])}
        for k in (2,3,4,5):
            counts,c=connected_weights(P.C,s,k);c=c*np.prod(w[None,:]**counts,axis=1)*np.exp(s*(counts@(P.r-P.div)))
            mat=np.exp(x@counts.T)*c;A=counts[:,i]
            out[k]=D2(mat.sum(1),mat@A,mat@(A*A))
        return out
    a,v,pairs,group=grouping(P);G=len(pairs);ind=np.eye(G)[group];gi=group[i]
    aa=np.exp(x+s*(P.r-P.div))*w;pw={j:aa**j for j in range(1,6)};val={j:pw[j]@ind for j in pw};sel={j:j*pw[j][:,i] for j in pw}
    def contract(T,parts,free):
        letters='abcde'[:len(parts)];arrays=[T];subs=[letters]
        for j,k in enumerate(parts):
            if j not in free:arrays.append(val[k]);subs.append('n'+letters[j])
        if len(free)==len(parts):return np.broadcast_to(T,(N,)+T.shape)
        return np.einsum(','.join(subs)+'->n'+''.join(letters[j] for j in free),*arrays,optimize=True)
    ans={}
    for k in (1,2,3,4,5):
        f=np.zeros(N);d=np.zeros((N,K));h=np.zeros_like(d)
        for part in partitions(k):
            T=tensor(float(s),tuple(pairs[:,0]),tuple(pairs[:,1]),part)
            if not np.any(T):continue
            cnt=Counter(part);first={};sizes=sorted(cnt)
            if len(part)==1:first[part[0]]=np.broadcast_to(T,(N,G))
            else:
                for ji,j in enumerate(sizes):
                    for l in sizes[ji:]:
                        if j==l and cnt[j]<2:continue
                        r=part.index(j);q=part.index(l) if j!=l else r+1
                        D=contract(T,part,(r,q))
                        mul=cnt[j]*cnt[l] if j!=l else cnt[j]*(cnt[j]-1)//2
                        h+=2*mul*D[:,gi,gi]*sel[j]*sel[l]
                        if j not in first:first[j]=np.einsum('nij,nj->ni',D,val[l])
                        if l not in first:first[l]=np.einsum('nij,ni->nj',D,val[j])
            j0=part[0];f+=np.sum(first[j0]*val[j0],1)
            for j,c in cnt.items():
                q=c*first[j][:,gi]*sel[j];d+=q;h+=j*q
        ans[k]=D2(f,d,h)
    return ans

def switch_diag(P,x,assets,order,nfactor,fraction,chunk=64):
    """Differentiate the SAME fixed quadrature as switch7.fast_switch."""
    full_a,full_v=factor_parts(P);a=np.sqrt(fraction)*full_a;h2=np.diag(P.C)-a*a
    z,w=roots_legendre(order);k=np.log(P.strike)
    y=np.concatenate([k+(z+1)*(hi-lo)/2+lo for lo,hi in zip(BANDS[:-1],BANDS[1:])])
    wt=np.concatenate([w*(hi-lo)/2 for lo,hi in zip(BANDS[:-1],BANDS[1:])])*np.exp(y)
    zf,wf=roots_hermitenorm(nfactor);wf/=np.sqrt(2*np.pi)
    if not np.any(a):zf=np.array([0.]);wf=np.array([1.])
    N=len(x);ix=np.asarray(assets);ans=[]
    for s in SCALES6:
        v=np.zeros(N);d=np.zeros((N,len(ix)));hh=np.zeros_like(d);h=np.sqrt(s*h2)
        for st in range(0,N,chunk):
            xx=x[st:st+chunk]
            for f,q in zip(zf,wf):
                t=(y[None,:,None]-xx[:,None,:]-s*P.b-np.sqrt(s)*f*a)/h
                lp=log_ndtr(t).sum(-1)
                ss=t[:,:,ix];der=np.exp(lp[:,:,None]-.5*ss*ss-.5*np.log(2*np.pi)-log_ndtr(ss))/h[ix]
                v[st:st+len(xx)]+=q*((-np.expm1(lp))@wt)
                d[st:st+len(xx)]+=q*np.einsum('nqi,q->ni',der,wt)
                hh[st:st+len(xx)]+=q*np.einsum('nqi,q->ni',der*ss/h[ix],wt)
        ans.append(D2(v,d,hh))
    return ans

def _raw(P,x,assets,short=True,constant_column=True):
    n=len(x);k=len(assets);out=[constant(n,k,1.)]
    for theta in (MAX_TEMPERATURES if P.case=='F4' else (None,)):
        g,B,Q=geo(P,x,assets,theta);out.append(g);out.extend(H(g,e) for e in WIDTHS)
        if P.case!='F4':
            for e in WIDTHS:
                z=g/e;out.extend((B*normal_cdf(z),.5*Q*normal_pdf(z)/e))
            for s in SCALES:
                for e in EPS:out.append(H(g+B*s,(Q*s+e**2).sqrt()))
    if P.case in ('F3','F5'):
        tail=[]
        for s in SCALES:
            js=cumulants(P,x,s,assets);m,v,k3,k4,k5=(js[k] for k in range(1,6))
            for e in EPS:
                var=v+e*e;h=var.sqrt();z=(m-P.strike)/h;den=normal_pdf(z);out.append(H(m-P.strike,h))
                if P.case=='F3':
                    nu=(var/(m*m)+1).log();sd=nu.sqrt();d2=((m/P.strike).log()-.5*nu)/sd
                    out.append(m*normal_cdf(d2+sd)-P.strike*normal_cdf(d2))
                out.append((-1./6)*k3*z*den/var)
                tail.extend((k4*(z*z-1)*den/(24*var*h),k5*(3*z-z*z*z)*den/(120*var*var)))
        out.extend(tail)
    elif P.case=='F4':
        out.extend(switch_diag(P,x,assets,32,8,.8));out.extend(switch_diag(P,x,assets,24,6,.4))
    if short:
        for theta in ((.002,.005,.012) if P.case=='F4' else (None,)):
            g,B,Q=geo(P,x,assets,theta)
            for e in (.0005,.0015):out.append(H(g,e))
            for s in SHORT_S:
                for e in SHORT_E:
                    if P.case=='F4' and s not in (.00032,.00128):continue
                    out.append(H(g+s*B,(s*Q+e*e).sqrt()))
    if constant_column:out.append(constant(n,k,1.))
    return np.column_stack([a.v for a in out]),np.stack([a.d for a in out],axis=-1),np.stack([a.h for a in out],axis=-1)

def raw_diag(P,x,assets,short=True,constant_column=True,chunk=256):
    data=[_raw(P,x[j:j+chunk],assets,short,constant_column) for j in range(0,len(x),chunk)]
    return tuple(np.concatenate(v,axis=0) for v in zip(*data))

def anchors(P,x,assets):
    """Two fixed marginal call/put directions per guarded asset.
    They are shape-sensitive basis features, not true basket prices.
    Return value, original generator, diagonal log derivatives.
    """
    ix=np.asarray(assets);n=len(x);k=len(ix);vv=[];ll=[];d1=[];d2=[]
    for i in ix:
        S=np.exp(x[:,i]);q=P.div[i];vol=P.vol[i];K=P.strike if P.case=='F4' else 1.
        weight=P.signed_w[i] if P.case=='F5' else 1. if P.case=='F4' else P.w[i]
        sign=np.sign(weight);scale=abs(weight)
        for t in (.005,.1):
            s=vol*np.sqrt(t);d=(np.log(S/K)+(P.r-q+.5*vol**2)*t)/s
            D=np.exp(-q*t);E=np.exp(-P.r*t);phi=np.exp(-.5*d*d)/SQ
            if sign>0:v=S*D*ndtr(d)-K*E*ndtr(d-s);delta=D*ndtr(d)
            else:v=K*E*ndtr(s-d)-S*D*ndtr(-d);delta=-D*ndtr(-d)
            gamma=D*phi/(S*s);v*=scale;delta*=scale;gamma*=scale
            f1=S*delta;f2=f1+S*S*gamma
            vv.append(v);ll.append(P.r*v-P.b[i]*f1-.5*P.C[i,i]*f2)
            d1.append(f1[:,None]*(ix==i));d2.append(f2[:,None]*(ix==i))
    return np.column_stack(vv),np.column_stack(ll),np.stack(d1,axis=-1),np.stack(d2,axis=-1)
