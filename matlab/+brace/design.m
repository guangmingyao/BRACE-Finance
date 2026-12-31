function [xb,xr]=design(P,o)
% Fix 50/12.5/12.5/12.5/12.5 blocks; only final blocks replaced.
n=o.Rows;seed=o.Seed;m=o.SamplingMethod;
base=brace.sample(P,n,seed+1300000,'ordinary',m);x0=[base(1:n/2,:);...
 brace.sample(P,n/8,seed+1310000,'interface',m);brace.sample(P,n/8,seed+1320000,'narrow',m)];
if contains(o.Design,'adaptive')
 assert(n==1024,'Published adaptive selection uses 1024 final rows');
 a=[brace.sample(P,128,seed+1311000,'interface',m);brace.sample(P,256,seed+1311100,'interface',m);brace.sample(P,128,seed+1311200,'interface',m)];
 b=[brace.sample(P,128,seed+1321000,'narrow',m);brace.sample(P,256,seed+1321100,'narrow',m);brace.sample(P,128,seed+1321200,'narrow',m)];
 [V,L]=brace.bank(P,x0);[Va,La]=brace.bank(P,a);[Vb,Lb]=brace.bank(P,b);
 ids=brace.doptimal(V,L,{Va,Vb},{La,Lb},128);xb=[x0;a(ids{1},:);b(ids{2},:)];
else
 xb=[x0;brace.sample(P,n/8,seed+1311000,'interface',m);brace.sample(P,n/8,seed+1321000,'narrow',m)];
end
xr=xb;
if contains(o.Design,'transport'),xr=[x0;brace.sample(P,n/4,seed+1335000,'transport',m)];end
end
