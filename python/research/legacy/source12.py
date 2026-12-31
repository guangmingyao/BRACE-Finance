"""Deterministic scaled log-time source interpolation with bounded adaptive
subdivision based only on the model-known lift residual at probe states."""
import numpy as np

def cheb_nodes(p):return (1-np.cos(np.pi*np.arange(p+1)/p))/2
def cheb_weights(p):
    w=(-1.)**np.arange(p+1);w[[0,-1]]*=.5;return w
def bary(x,nodes,w,values):
    dx=x-nodes;j=np.argmin(abs(dx))
    if abs(dx[j])<1e-13:return values[:,j]
    a=w/dx;return values@a/a.sum()

def initial_edges():return 2.**np.arange(-20,1)
def plan_edges(lift,order=5,tol=.01,max_splits=4):
    """Choose at most max_splits bisections of log-time dyadic intervals.
    Pilot midpoint score normalized by RMS of actual scaled residual+floor.
    Deterministic; no reference label or final validation sample."""
    edges=initial_edges();n=cheb_nodes(order);w=cheb_weights(order)
    rows=[];scores=[]
    for a,b in zip(edges[:-1],edges[1:]):
        ts=a*(b/a)**n;v=-lift.residual(ts)*np.sqrt(ts)
        # two disjoint probe nodes; geometric interval coordinates
        q=np.array([.19,.63]);tt=a*(b/a)**q;ref=-lift.residual(tt)*np.sqrt(tt)
        pred=np.column_stack([bary(x,n,w,v) for x in q])
        den=max(np.sqrt(np.mean(ref*ref)),1e-7)
        e=float(np.sqrt(np.mean((pred-ref)**2))/den);scores.append(e)
        rows.append(dict(left=a,right=b,probe_relative_rms=e))
    use=[i for i in np.argsort(-np.asarray(scores),kind='stable')[:max_splits] if scores[i]>tol]
    for j,r in enumerate(rows):r['split']=j in use
    return np.sort(np.r_[edges,[np.sqrt(edges[i]*edges[i+1]) for i in use]]),rows

class CachedSource12:
    def __init__(self,lift,edges=None,order=5):
        self.lift=lift;self.edges=initial_edges() if edges is None else np.asarray(edges)
        self.order=order;self.q=cheb_nodes(order);self.w=cheb_weights(order);self.val=[]
        cache={}
        for a,b in zip(self.edges[:-1],self.edges[1:]):
            t=a*(b/a)**self.q;t[0]=a;t[-1]=b
            new=[float(s) for s in t if float(s) not in cache]
            if new:
                for s,v in zip(new,(-lift.residual(new)*np.sqrt(new)).T):cache[s]=v.copy()
            self.val.append(np.column_stack([cache[float(s)] for s in t]))
        self.npoints=len(cache)
    def __call__(self,t):
        t=np.asarray(t);out=np.empty((len(self.lift.x),len(t)))
        small=np.flatnonzero(t<self.edges[0])
        if len(small):out[:,small]=-self.lift.residual(t[small])
        for j,s in enumerate(t):
            if s<self.edges[0]:continue
            k=np.clip(np.searchsorted(self.edges,s,side='right')-1,0,len(self.edges)-2)
            a,b=self.edges[k:k+2];q=np.log(s/a)/np.log(b/a)
            out[:,j]=bary(q,self.q,self.w,self.val[k])/np.sqrt(s)
        return out
    def audit(self,t):
        ex=-self.lift.residual(t);pr=self(t);den=np.sqrt(np.mean(ex*ex,axis=0));ab=np.sqrt(np.mean((pr-ex)**2,axis=0))
        return ab,ab/np.maximum(den,1e-300),den
