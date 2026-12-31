function [Z,DZ]=trajectory(sol,t)
t=t(:)';assert(all(t>=0&t<=sol.mesh(end)),'Query times outside maturity interval');
Z=zeros(sol.rank,numel(t));DZ=Z;J=numel(sol.mesh)-1;
for j=1:J
 a=sol.mesh(j);b=sol.mesh(j+1);dt=b-a;
 ids=find(t>=a & (t<b|j==J));
 if isempty(ids),continue,end
 [T,D]=brace.timebasis((t(ids)-a)/dt,sol.degree);
 Z(:,ids)=sol.trace(:,j)+sol.coeff(:,:,j)*T';
 DZ(:,ids)=sol.coeff(:,:,j)*D'/dt;
end
end
