function [Y,R,G,H]=maximum(P,x,t,theta,nf,nq,ix,kind)
% Conditional maximum threshold integration. kind='lift' includes
% finite-factor time defect; kind='feature' computes full spatial L.
% kind='reference' allows full covariance; never used by fit.
if nargin<7,ix=[];end
if nargin<8,kind='lift';end
assert(strcmp(P.id,'F5')&&theta>=0&&theta<=1);
if ~strcmp(kind,'reference'),assert(theta<1,'No full-covariance price in basis/lift');end
assert(P.rho>0||strcmp(kind,'reference'),'Maximum lift requires positive correlation');
n=size(x,1);Y=zeros(n,1);R=Y;G=zeros(n,numel(ix));H=G;
if t==0,Y=brace.payoff(P,x);assert(isempty(ix),'Greeks at tau=0 not returned');return,end
a=sqrt(theta)*P.a;v=P.vol.^2-a.^2;sig=sqrt(t*v);
if theta==0,nf=1;end
[z,w]=brace.quadrature(nf,'normal');[q,wq]=brace.quadrature(nq,'legendre');
if strcmp(kind,'feature')
 bands=[0 .15 .35 .65 1.1 2.5];ys=[];ws=[];
 for k=1:numel(bands)-1
  l=bands(k);u=bands(k+1);
  ys=[ys;log(P.K)+l+(q+1)*(u-l)/2];ws=[ws;wq*(u-l)/2]; %#ok<AGROW>
 end
end
for f=1:numel(z)
 for i=1:n
  m=x(i,:)+t*P.b+sqrt(t)*z(f)*a;
  if strcmp(kind,'feature')
   y=ys; ww=ws.*exp(y)*w(f);
  else
   lo=max(log(P.K),max(m-12*sig));hi=max(lo,max(m+12*sig));
   y=lo+(q+1)*(hi-lo)/2;ww=wq*(hi-lo)/2.*exp(y-P.r*t)*w(f);
   Y(i)=Y(i)+w(f)*exp(-P.r*t)*(exp(lo)-P.K);
  end
  u=(y-m)./sig;[~,~,lc]=brace.normal(u);lp=sum(lc,2);
  surv=-expm1(lp);Y(i)=Y(i)+sum(ww.*surv);
  lm=-.5*u.^2-.5*log(2*pi)-log(sig)-lc;
  h=exp(lm+.5*lp); % product-half scaled ratios, stable tails
  gi=exp(lm+lp); % true first derivative density
  if strcmp(kind,'feature')
   % H_ii=gi.*u/sig; H_ij=-h_i*h_j; grad=gi.
   diagv=(gi.*u./sig)*(P.vol.^2)';
   fac=h.*P.a;cross=.5*(sum(fac,2).^2-sum(fac.^2,2));
   R(i)=R(i)+sum(ww.*(P.r*surv-gi*P.b'-.5*diagv+cross));
  elseif strcmp(kind,'lift')
   fac=h.*P.a;cross=.5*(sum(fac,2).^2-sum(fac.^2,2));
   mismatch=(1-theta)*cross;
   defect=z(f)*(gi*a')/(2*sqrt(t))-.5*((gi.*u./sig)*(a.^2)')+theta*cross;
   R(i)=R(i)+sum(ww.*(mismatch+defect));
  end
  if ~isempty(ix)
   G(i,:)=G(i,:)+sum(ww.*gi(:,ix),1);
   H(i,:)=H(i,:)+sum(ww.*gi(:,ix).*u(:,ix)./sig(ix),1);
  end
 end
end
end
