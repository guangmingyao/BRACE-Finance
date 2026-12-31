function fit=polynomial(P,degree,seed,n,method)
% Independent polynomial PDE comparator, true generator and exact time evolution
% for approximated payoff. No reference prices are used.
if nargin<4,n=4096;end
if nargin<5,method='sobol';end
assert(P.d<=8,'Published polynomial comparator limited to <=8D');
[V,E]=eig(P.C);[lam,ord]=sort(diag(E),'descend');Q=V(:,ord);scale=sqrt(diag(Q'*P.Sigma*Q)+P.T*lam)';
alpha=indices(P.d,degree);xi=brace.normals(P.d,n,seed,method);x=(xi.*scale)*Q';
M=features(xi,zeros(1,P.d),alpha,degree);
% Pivoted QR solution using MATLAB backslash (rectangular QR).
c=M\brace.payoff(P,x);
fit=struct('model',P,'degree',degree,'Q',Q,'scale',scale,'lambda',lam','alpha',alpha,'c',c);
end
function a=indices(d,p)
if d==1,a=(0:p)';return,end
a=[];for i=0:p,b=indices(d-1,p-i);a=[a;[i*ones(size(b,1),1),b]];end
end
function M=features(m,v,alpha,p)
n=size(m,1);d=size(m,2);H=ones(n,d,p+1);
if p>=1,H(:,:,2)=m;end
for j=1:p-1,H(:,:,j+2)=(m.*H(:,:,j+1)+sqrt(j)*(v-1).*H(:,:,j))/sqrt(j+1);end
M=ones(n,size(alpha,1));for i=1:d
 for a=0:p,ids=alpha(:,i)==a;M(:,ids)=M(:,ids).*H(:,i,a+1);end
end
end
