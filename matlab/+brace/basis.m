function [C,info]=basis(P,x,V,L,labels,o)
% Repeated sampled sigma(L+sigma I)^-1 actions on payoff AND lifted source.
nv=find(strcmp(labels,'appended_constant'))-1;ids=1:nv;
if ~o.FifthOrder,ids=ids(~strcmp(labels(ids),'cumulant5'));end
v=V(:,ids);l=L(:,ids);W=brace.graph(v,l,size(v,2),1e-11);A=v*W;B=l*W;
Q=zeros(size(v,2),0);h=brace.payoff(P,x);h=h/max(sqrt(mean(h.^2)),1e-300);
for sigma=[1 4 16 64 256 1024 4096 16384]
 [X,U]=brace.pinv_scaled(B+sigma*A,1e-12);q=h;
 for j=1:o.PayoffPowers
  c=X*(U'*(sigma*q));Q(:,end+1)=W*c;q=A*c; %#ok<AGROW>
 end
end
tau=[1e-4 5e-4 .002 .01 .05 .25 1];
if o.SourcePowers>0
 [~,R]=brace.lift(P,x,tau,0);F=-R;
 for t=1:numel(tau)
  sigma=1/tau(t);q=F(:,t);q=q/max(sqrt(mean(q.^2)),1e-300);
  [X,U]=brace.pinv_scaled(B+sigma*A,1e-12);
  for j=1:o.SourcePowers
   c=X*(U'*(sigma*q));Q(:,end+1)=W*c;q=A*c; %#ok<AGROW>
  end
 end
end
C0=Q*brace.graph(v*Q,l*Q,o.ActionCap,1e-10);
cols=[ids,nv+1];B0=blkdiag(C0,1);
if o.Anchors,cols=[cols,nv+2:size(V,2)];B0=blkdiag(B0,eye(2*numel(P.assets)));end
C=zeros(size(V,2),size(B0,2));C(cols,:)=B0;
C=C*brace.graph(V*C,L*C,size(C,2),1e-12);
info=struct('BankColumns',size(V,2),'ActionCount',size(Q,2),'Rank',size(C,2),...
 'GraphDefect',norm(([V*C;.03*L*C]'*[V*C;.03*L*C])/size(V,1)-eye(size(C,2)),2));
end
