"""Exact factor-grouped cumulants, using the law of total cumulance.
Supports the frozen equicorrelation, independent and signed cases.
The AR(1) case deliberately uses the exact dense Stage 6 fallback <=16.
"""
from functools import lru_cache
from math import factorial
from collections import Counter
import numpy as np
from cumulant6 import graph_masks,cumulant_jet
from operator_basis import Jet,H,operator_bank,SCALES,EPS
from moment_basis import normpdf,normcdf,logjet

def factor_parts(P):
    if P.correlation=='equicorrelation': a=np.sqrt(.35)*P.vol
    elif P.correlation=='signed': a=.55*(-1.)**np.arange(P.d)*P.vol
    elif P.correlation=='independent': a=np.zeros(P.d)
    else: raise ValueError('not diagonal plus one factor')
    v=np.diag(P.C)-a*a
    if np.min(v)<=0 or not np.allclose(P.C,np.diag(v)+np.outer(a,a),rtol=1e-13,atol=1e-15):
        raise ValueError('factor decomposition does not match full covariance')
    return a,v

def partitions(n,m=1):
    if n==0:
        yield ()
    else:
        for j in range(m,n+1):
            for rest in partitions(n-j,j):yield (j,)+rest

@lru_cache(None)
def scalar_connected(order,M):
    if order==1:return 1.
    _,masks=graph_masks(order)
    return sum(M**len(g) for g in masks)

@lru_cache(maxsize=512)
def tensor(s,load,idio,parts):
    """Coefficient tensor for one integer partition, weighted by the
    number of set partitions of those block sizes. All grouped random
    variables are kept exactly, not approximated by a Gaussian closure."""
    a=np.array(load);v=np.array(idio);m=len(parts);G=len(a)
    mult=factorial(sum(parts))
    for j,c in Counter(parts).items():mult/=factorial(j)**c*factorial(c)
    if m==1:out=np.ones((G,))
    else:
        # Cumulant of normalized common-factor lognormals.
        if not np.any(a):return np.zeros((G,)*m)
        edges,masks=graph_masks(m)
        factors=[]
        for i,j in edges:
            shape1=[1]*m;shape2=[1]*m;shape1[i]=G;shape2[j]=G
            factors.append(np.expm1(s*parts[i]*parts[j]*a.reshape(shape1)*a.reshape(shape2)))
        out=np.zeros((G,)*m)
        for mask in masks:
            z=1.
            for e in mask:z=z*factors[e]
            out+=z
    for i,j in enumerate(parts):
        shape=[1]*m;shape[i]=G
        fac=np.array([scalar_connected(j,float(np.expm1(s*vg))) for vg in v])
        fac*=np.exp(.5*s*a*a*j*(j-1))
        out*=fac.reshape(shape)
    return mult*out

def grouping(P):
    a,v=factor_parts(P)
    # Group by loading AND idiosyncratic variance, not merely volatility;
    # np.unique preserves exact float values used by the frozen model.
    pairs,groups=np.unique(np.column_stack((a,v)),axis=0,return_inverse=True)
    return a,v,pairs,groups

def grouped_jets(P,x,s,orders=(1,2,3,4,5),chunk=256):
    if P.case not in ('F3','F5'):raise ValueError('weighted baskets only')
    if P.correlation=='ar1':
        from moment_basis import moments
        if P.d>16:raise ValueError('exact AR1 fallback limited to d<=16')
        m,v,k3=moments(P,x,s)
        return {k:({1:m,2:v,3:k3}[k] if k<4 else cumulant_jet(P,x,s,k)) for k in orders}
    a,v,pairs,group=grouping(P);G=len(pairs);ind=np.eye(G)[group]
    w=P.w if P.case=='F3' else P.signed_w
    # Coefficient tensors cache across dimensions, samples and seeds
    # whenever the set of frozen volatility/factor groups is identical.
    terms={k:[(p,tensor(float(s),tuple(pairs[:,0]),tuple(pairs[:,1]),p)) for p in partitions(k)] for k in orders}
    output={k:[] for k in orders}
    for start in range(0,len(x),chunk):
        xx=x[start:start+chunk];N=len(xx)
        aa=np.exp(xx+s*(P.r-P.div))*w
        powers={j:aa**j for j in range(1,11)}
        val={j:powers[j]@ind for j in range(1,6)}
        act={j:(powers[j]*(j*P.b+.5*j*j*np.diag(P.C)))@ind for j in range(1,6)}
        common={j:(j*powers[j]*a)@ind for j in range(1,6)}
        gam={}
        def gamma(j,k):
            key=tuple(sorted((j,k)))
            if key not in gam:
                g=common[key[0]][:,:,None]*common[key[1]][:,None,:]
                diag=(key[0]*key[1]*powers[sum(key)]*v)@ind
                ii=np.arange(G);g[:,ii,ii]+=diag
                gam[key]=g
            return gam[key] if j<=k else gam[key].transpose(0,2,1)
        def contract(T,parts,free):
            m=len(parts);letters='abcde'[:m]
            inputs=[T]; subs=[letters]
            for i,j in enumerate(parts):
                if i not in free:inputs.append(val[j]);subs.append('n'+letters[i])
            if len(free)==m:
                # no state-dependent contracted slot
                return np.broadcast_to(T,(N,)+T.shape)
            return np.einsum(','.join(subs)+'->n'+''.join(letters[i] for i in free),*inputs,optimize=True)
        for k in orders:
            f=np.zeros(N);g=np.zeros((N,P.d));A=np.zeros(N)
            for parts,T in terms[k]:
                if not np.any(T):continue
                cnt=Counter(parts);m=len(parts)
                # For symmetric slots with equal sizes, compute one derivative.
                first={}
                if m==1:
                    first[parts[0]]=np.broadcast_to(T,(N,G))
                else:
                    # Compute second partials once per unique pair. Reuse them
                    # for the first partials by contracting one free slot.
                    sizes=sorted(cnt)
                    for ii,j in enumerate(sizes):
                        for l in sizes[ii:]:
                            if j==l and cnt[j]<2:continue
                            i=parts.index(j);q=parts.index(l) if l!=j else i+1
                            D2=contract(T,parts,(i,q))
                            mul=cnt[j]*cnt[l] if j!=l else cnt[j]*(cnt[j]-1)//2
                            A+=mul*np.sum(D2*gamma(j,l),axis=(1,2))
                            if j not in first:first[j]=np.einsum('nij,nj->ni',D2,val[l])
                            if l not in first:first[l]=np.einsum('nij,ni->nj',D2,val[j])
                j0=parts[0];f+=np.sum(first[j0]*val[j0],axis=1)
                for j,c in cnt.items():
                    D=c*first[j]
                    g+=D[:,group]*(j*powers[j]);A+=np.sum(D*act[j],axis=1)
            output[k].append(np.column_stack((f,g,A)))
    ans={}
    for k in orders:
        q=np.vstack(output[k]);ans[k]=Jet(q[:,0],q[:,1:-1],q[:,-1],P.C)
    return ans

def grouped_bank(P,x,scales=SCALES,eps=EPS,compact=False):
    """Preserves Stage 6 dictionary in full mode, exactly to rounding.
    Compact mode omits generic local operator columns but keeps all
    cumulant-informed payoff columns and the original payoff bank.
    """
    base=operator_bank(P,x,'payoff' if compact else 'union')
    V=[];L=[];labels=[];E=[];D=[];el=[]
    for s in scales:
        js=grouped_jets(P,x,s)
        m,v,k3,k4,k5=(js[k] for k in range(1,6))
        for e in eps:
            var=v+e*e;h=var.sqrt();z=(m-P.strike)/h
            den=normpdf(z)
            old=[(H(m-P.strike,h),f'normal-moment({s},{e})')]
            if P.case=='F3':
                nu=logjet(var/(m*m)+1.);sd=nu.sqrt();d2=(logjet(m/P.strike)-.5*nu)/sd
                old.append((m*normcdf(d2+sd)-P.strike*normcdf(d2),f'lognormal-moment({s},{e})'))
            old.append(((-1./6)*k3*z*den/var,f'skew-moment({s},{e})'))
            for j,label in old:V.append(j.v);L.append(P.r*j.v-j.a);labels.append(label)
            for j,label in [(k4*(z*z-1)*den/(24*var*h),f'cumulant4({s},{e})'),
                            (k5*(3*z-z*z*z)*den/(120*var*var),f'cumulant5({s},{e})')]:
                E.append(j.v);D.append(P.r*j.v-j.a);el.append(label)
    return np.column_stack((base[0],np.column_stack(V),np.column_stack(E))),np.column_stack((base[1],np.column_stack(L),np.column_stack(D))),base[2]+labels+el
