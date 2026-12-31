function B=graph(V,L,cap,tol)
X=[V;.03*L]/sqrt(size(V,1));sc=sqrt(sum(X.^2,1));
ids=find(sc>max(max(sc)*1e-12,1e-300));assert(~isempty(ids),'Empty graph bank');
[~,S,W]=svd(X(:,ids)./sc(ids),'econ');s=diag(S);r=min(cap,sum(s>s(1)*tol));
B=zeros(size(V,2),r);B(ids,:)=W(:,1:r)./sc(ids)'./s(1:r)';
end
