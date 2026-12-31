function [x,w]=quadrature(n,kind)
% Golub-Welsch: Legendre on [-1,1] or standard normal Gauss-Hermite.
switch kind
case 'legendre'
 k=1:n-1;b=k./sqrt(4*k.^2-1);mu=2;
case 'normal'
 b=sqrt(1:n-1);mu=1;
otherwise,error('Unknown quadrature');
end
if n==1,x=0;w=mu;return,end
[U,D]=eig(diag(b,1)+diag(b,-1));[x,i]=sort(diag(D));w=mu*U(1,i)'.^2;
end
