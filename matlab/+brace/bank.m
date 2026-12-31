function [V,L,labels,D,H]=bank(P,x,ix)
% Exact archived bank ordering, using public F4=spread, F5=maximum.
% D,H optional selected log derivatives (N by selected assets by bank).
if nargin<3,ix=[];end
n=size(x,1);assert(size(x,2)==P.d);
% Bound memory for high-dimensional evaluations.
if n>128
 V=[];L=[];D=[];H=[];
 for a=1:128:n
  [v,l,labels,g,h]=brace.bank(P,x(a:min(n,a+127),:),ix);
  V=[V;v];L=[L;l];if ~isempty(ix),if a==1,D=g;H=h;else,D=cat(1,D,g);H=cat(1,H,h);end,end %#ok<AGROW>
 end
 return
end
V=zeros(n,0);L=V;labels={};D=zeros(n,numel(ix),0);H=D;
eps0=[.0025 .01 .04];scales=[.001 .004 .016 .064 .25 1];
width=[.005 .01 .02 .04 .08 .16 .32];
zero=brace.Jet(zeros(n,1),zeros(n,P.d),zeros(n,1),P,ix);
push(zero+1,'1');
if strcmp(P.id,'F5'),theta=[.01 .025 .05 .1];else,theta=NaN;end
for th=theta
 [g,b,q]=brace.geometry(P,x,th,ix);
 push(g,'g');
 for e=width,push(brace.H(g,e),'H');end
 if ~strcmp(P.id,'F5')
  for e=width
   z=g/e;push(b.*cdf(z),'B_Hg');push(.5*q.*pdf(z)/e,'Q_Hgg');
  end
  for s=scales
   for e=eps0,push(brace.H(g+s*b,sqrt(s*q+e^2)),'local');end
  end
 end
end
if any(strcmp(P.id,{'F3','F4'}))
 % Python bank appends normal, lognormal (F3), skew terms first,
 % followed by fourth/fifth cumulant columns for all scales.
 hi={};hn={};
 for s=scales
  j=brace.cumulants(P,x,s,ix);m=j{1};var0=j{2};
  for e=eps0
   v=var0+e^2;h=sqrt(v);z=(m-P.K)/h;f=pdf(z);
   push(brace.H(m-P.K,h),'normal-moment');
   if strcmp(P.id,'F3')
    nu=log(v/(m*m)+1);sd=sqrt(nu);d2=(log(m/P.K)-.5*nu)/sd;
    push(m.*cdf(d2+sd)-P.K*cdf(d2),'lognormal-moment');
   end
   push((-1/6)*j{3}.*z.*f/v,'skew-moment');
   hi{end+1}=j{4}.*(z*z-1).*f/(24*v*h);hn{end+1}='cumulant4'; %#ok<AGROW>
   hi{end+1}=j{5}.*(3*z-z^3).*f/(120*v*v);hn{end+1}='cumulant5'; %#ok<AGROW>
  end
 end
 for j=1:numel(hi),push(hi{j},hn{j});end
elseif strcmp(P.id,'F5')
 for theta=[.8 .4]
  if theta==.8,nf=8;nq=32;else,nf=6;nq=24;end
  for s=[.0005 .002 .008 .032 .128 .5 1]
   [v,l,g,h]=brace.maximum(P,x,s,theta,nf,nq,ix,'feature');
   pushraw(v,l,g,h,'factor-surrogate');
  end
 end
end
if strcmp(P.id,'F5'),theta=[.002 .005 .012];short=[.00032 .00128];else,theta=NaN;short=[.00002 .00008 .00032 .00128 .00512];end
for th=theta
 [g,b,q]=brace.geometry(P,x,th,ix);
 for e=[.0005 .0015],push(brace.H(g,e),'shortH');end
 for s=short
  for e=[.0002 .0008],push(brace.H(g+s*b,sqrt(s*q+e^2)),'shortLocal');end
 end
end
push(zero+1,'appended_constant');
for i=P.assets
 S=exp(x(:,i));K=1;weight=P.w(i);
 if strcmp(P.id,'F5'),K=P.K;weight=1;end
 for t=[.005 .1]
  sig=P.vol(i)*sqrt(t);d1=(log(S/K)+(P.r-P.q(i)+.5*P.vol(i)^2)*t)/sig;
  [F,f]=brace.normal(d1);[F2,~]=brace.normal(d1-sig);
  disc=exp(-P.r*t);div=exp(-P.q(i)*t);
  if weight>0,v=S*div.*F-K*disc.*F2;delta=div*F;
  else,v=K*disc.*brace.normal(sig-d1)-S*div.*brace.normal(-d1);delta=-div*brace.normal(-d1);end
  g=abs(weight)*S.*delta;h=g+abs(weight)*S.*div.*f/sig;
  v=abs(weight)*v;ell=P.r*v-P.b(i)*g-.5*P.vol(i)^2*h;
  pushraw(v,ell,g.*(ix==i),h.*(ix==i),'anchor');
 end
end
 function push(J,name)
  pushraw(J.v,P.r*J.v-J.a,J.g(:,ix),J.h,name);
 end
 function pushraw(v,l,g,h,name)
  V(:,end+1)=v;L(:,end+1)=l;labels{end+1}=name;
  if ~isempty(ix),D(:,:,end+1)=g;H(:,:,end+1)=h;end
 end
end
