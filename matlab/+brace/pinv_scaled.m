function [X,U]=pinv_scaled(M,tol)
sc=max(sqrt(sum(M.^2,1)),1e-300);[U,S,W]=svd(M./sc,'econ');s=diag(S);
k=s>s(1)*tol;X=W(:,k)./s(k)'./sc';U=U(:,k);
end
