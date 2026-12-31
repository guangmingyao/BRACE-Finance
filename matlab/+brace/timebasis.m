function [V,D]=timebasis(x,p)
% lambda_k=P_k(2*x-1)-(-1)^k; derivative in normalized time x.
x=x(:);z=2*x-1;v0=ones(size(z));v1=z;d0=zeros(size(z));d1=2*v0;
V=zeros(numel(z),p);D=V;
V(:,1)=v1+1;D(:,1)=d1;
for j=2:p
 v=((2*j-1)*z.*v1-(j-1)*v0)/j;
 d=((2*j-1)*(2*v1+z.*d1)-(j-1)*d0)/j;
 V(:,j)=v-(-1)^j;D(:,j)=d;v0=v1;v1=v;d0=d1;d1=d;
end
end
