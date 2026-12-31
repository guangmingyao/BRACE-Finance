function [Y,U]=direct(P,x,t,method,paths,reps,seed)
% Price-only direct comparator, matched query states, no PDE fit.
% MC (IID PCA), scrambled Sobol PCA RQMC, conditional RQMC, or max quadrature.
switch method
case 'conditional'
 [Y,U]=brace.reference(P,x,t,'Paths',paths,'Replicates',reps,'Seed',seed);return
case 'maxGHGL'
 Y=zeros(size(x,1),numel(t));for j=1:numel(t),Y(:,j)=brace.maximum(P,x,t(j),1,24,96,[],'reference');end
 U=nan(size(Y));return % uncertainty audit excluded from price-only timing
case 'MC',law='iid';
case 'RQMC',law='sobol';
otherwise,error('Unknown direct method');
end
[V,E]=eig(P.C);[lam,idx]=sort(diag(E),'descend');A=V(:,idx).*sqrt(lam)';
Y=zeros(size(x,1),numel(t));U=Y;S=exp(x);
for j=1:numel(t)
 tau=t(j);if tau==0,Y(:,j)=brace.payoff(P,x);continue,end
 z=zeros(size(x,1),reps);disc=exp(-P.r*tau);ctrl=S*(P.w.*exp(-P.q*tau))';
 for k=1:reps
  q=brace.normals(P.d,paths,seed+k,law);
  for st=1:4096:paths
   rows=st:min(st+4095,paths);shift=tau*P.b+sqrt(tau)*(q(rows,:)*A');
   for i=1:size(x,1)
    xx=x(i,:)+shift;v=disc*brace.payoff(P,xx);
    if strcmp(P.id,'F4'),v=v-.5*(disc*(exp(xx)*P.w')-ctrl(i));end
    z(i,k)=z(i,k)+sum(v)/paths;
   end
  end
 end
 Y(:,j)=mean(z,2);U(:,j)=std(z,0,2)/sqrt(reps);
end
end
