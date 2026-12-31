from models import states
from run_stage13 import interface
from stress9 import stress_states
from graph13 import doptimal
from verify_results11 import raw
from run_stage6 import timed
import numpy as np

def design14(P,seed,ix):
    """Budget accounting: each bank block evaluated once; standalone
    costs charge every block that a particular design requires."""
    blocks={};cost={};xy={}
    def add(name,x):
        xy[name]=x;blocks[name],cost[name]=timed(raw,P,x,ix)
    add('uniform',states(P.d,1024,seed+1300000))
    # Sharing first 512 of uniform would not be the same Sobol design
    # when independent candidate blocks are needed; use actual prefix.
    add('base',xy['uniform'][:512])
    add('b0',interface(P,128,seed+1310000));add('n0',stress_states(P,128,seed+1320000))
    for tag,fun,offset in [('b',interface,1311000),('n',stress_states,1321000)]:
        for i,n in enumerate((128,256,128)):add(tag+str(i+1),fun(P,n,seed+offset+100*i))
    def stack(names):
        return np.vstack([xy[k] for k in names]),np.vstack([blocks[k][0] for k in names]),np.vstack([blocks[k][1] for k in names])
    X0,V0,L0=stack(['base','b0','n0'])
    Xb,Vb,Lb=stack(['b1','b2','b3']);Xn,Vn,Ln=stack(['n1','n2','n3'])
    (choice,logs),sel=timed(doptimal,V0,L0,[(Vb,Lb),(Vn,Ln)])
    (ib,inn)=choice
    Xf,Vf,Lf=np.vstack((X0,Xb[:128],Xn[:128])),np.vstack((V0,Vb[:128],Vn[:128])),np.vstack((L0,Lb[:128],Ln[:128]))
    Xa,Va,La=np.vstack((X0,Xb[ib],Xn[inn])),np.vstack((V0,Vb[ib],Vn[inn])),np.vstack((L0,Lb[ib],Ln[inn]))
    g=np.r_[np.zeros(512,int),np.ones(128,int),np.full(128,2),np.ones(128,int),np.full(128,2)]
    fixedcost=sum(cost[k] for k in ('base','b0','n0','b1','n1'))
    adaptcost=sum(cost[k] for k in cost if k!='uniform')+sel
    full={'uniform':(xy['uniform'],*blocks['uniform'],np.zeros(1024,int),cost['uniform']),
      'fixed':(Xf,Vf,Lf,g,fixedcost),'adaptive':(Xa,Va,La,g,adaptcost)}
    return full,ib,inn,logs,sel,cost['uniform']+fixedcost-cost['base']

