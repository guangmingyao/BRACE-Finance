function [Y,R,D,H]=lift(P,x,t,theta,ix)
% R=(partial_tau+L)ell using analytic cancellation. R at zero is not used.
if nargin<4,theta=.75;end
if nargin<5,ix=[];end
n=size(x,1);t=t(:)';Y=zeros(n,numel(t));R=Y;
D=zeros(n,numel(t),numel(ix));H=D;
if strcmp(P.id,'F5')
 for j=1:numel(t)
  [Y(:,j),R(:,j),g,h]=brace.maximum(P,x,t(j),theta,4,40,ix,'lift');
  if ~isempty(ix),D(:,j,:)=reshape(g,n,1,[]);H(:,j,:)=reshape(h,n,1,[]);end
 end
 return
end
[g,B,Q]=brace.geometry(P,x,[],ix);
assert(all(Q.v>0),'Positive payoff variance required');
gB=brace.cross(P,g.g,B.g);BB=brace.cross(P,B.g,B.g);
gQ=brace.cross(P,g.g,Q.g);BQ=brace.cross(P,B.g,Q.g);QQ=brace.cross(P,Q.g,Q.g);
for j=1:numel(t)
 s=t(j);
 if s==0,Y(:,j)=brace.payoff(P,x);assert(isempty(ix),'Greeks at tau=0 not returned');continue,end
 m=g+s*B;eta=sqrt(s*Q);z=m.v./eta.v;[F,f]=brace.normal(z);
 ell=brace.H(m,eta);disc=exp(-P.r*s);Y(:,j)=disc*ell.v;
 Ae=s*Q.a./(2*eta.v)-s^2*QQ./(8*eta.v.^3);
 Gme=s./(2*eta.v).*(gQ+s*BQ);Gee=s^2./(4*eta.v.^2).*QQ;
 R(:,j)=disc*(-s*F.*B.a-f.*Ae-.5*f./eta.v.*(2*s*gB+s^2*BB-2*z.*Gme+z.^2.*Gee));
 if ~isempty(ix),D(:,j,:)=reshape(disc*ell.g(:,ix),n,1,[]);H(:,j,:)=reshape(disc*ell.h,n,1,[]);end
end
end
