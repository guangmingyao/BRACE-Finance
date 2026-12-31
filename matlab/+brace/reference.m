function [Y,U,D,G]=reference(P,x,t,varargin)
% Independent reference: F1/F2 analytical; F3/F4 conditional RQMC;
% F5 full-covariance conditional GH/GL (order difference uncertainty).
a=inputParser;addParameter(a,'Paths',2^14);addParameter(a,'Replicates',8);
addParameter(a,'Seed',977001);addParameter(a,'SamplingMethod','sobol');addParameter(a,'Assets',[]);
addParameter(a,'FactorOrder',32);addParameter(a,'ThresholdOrder',96);parse(a,varargin{:});o=a.Results;
t=t(:)';n=size(x,1);ix=o.Assets;Y=zeros(n,numel(t));U=Y;D=zeros(n,numel(t),numel(ix));G=D;
if ~isempty(ix),assert(all(t>0));end
switch P.id
case {'F1','F2'}
 for j=1:numel(t)
  s=t(j);if s==0,Y(:,j)=brace.payoff(P,x);continue,end
  m=(x+s*P.b)*P.w';v=s*(P.w*P.C*P.w');d2=(m-log(P.K))/sqrt(v);d1=d2+sqrt(v);
  [F,f]=brace.normal(d1);A=exp(-P.r*s+m+v/2);
  Y(:,j)=A.*F-P.K*exp(-P.r*s)*brace.normal(d2);
  for k=1:numel(ix)
   i=ix(k);dd=P.w(i)*A.*F;hh=P.w(i)^2*A.*(F+f/sqrt(v));
   D(:,j,k)=dd./exp(x(:,i));G(:,j,k)=(hh-dd)./(P.K0*exp(2*x(:,i)));
  end
 end
case 'F5'
 for j=1:numel(t)
  s=t(j);[Y(:,j),~,d,h]=brace.maximum(P,x,s,1,o.FactorOrder,o.ThresholdOrder,ix,'reference');
  Lo=brace.maximum(P,x,s,1,max(2,o.FactorOrder-8),o.ThresholdOrder,[],'reference');U(:,j)=abs(Y(:,j)-Lo);
  if ~isempty(ix)
   D(:,j,:)=reshape(d./exp(x(:,ix)),n,1,[]);
   G(:,j,:)=reshape((h-d)./(P.K0*exp(2*x(:,ix))),n,1,[]);
  end
 end
otherwise
 w=P.w;sg=sign(w(:));k=1/sqrt(sg'*(P.C\sg));R=P.C-k^2*(sg*sg');
 [V,Z]=eig((R+R')/2);[lam,ord]=sort(diag(Z),'descend');F=V(:,ord(1:end-1)).*sqrt(max(lam(1:end-1),0))';
 S=exp(x);pos=w>0;neg=w<0;assert(o.Replicates>=2);
 for j=1:numel(t)
  s=t(j);if s==0,Y(:,j)=brace.payoff(P,x);continue,end
  h=k*sqrt(s);eh=exp(.5*h*h);disc=exp(-P.r*s);control=S*(w.*exp(-P.q*s))';
  E=zeros(n,o.Replicates);De=zeros(n,numel(ix),o.Replicates);Ge=De;
  for rep=1:o.Replicates
   z=brace.normals(P.d-1,o.Paths,o.Seed+rep-1,o.SamplingMethod);
   % Work in bounded blocks to avoid a huge test-state x path matrix.
   for st=1:4096:o.Paths
    jj=st:min(st+4095,o.Paths);a0=exp(s*P.b+sqrt(s)*(z(jj,:)*F'));
    Ap=(S(:,pos).*w(pos))*a0(:,pos)';
    if any(neg)
     Am=(S(:,neg).*(-w(neg)))*a0(:,neg)';
     z0=(.5*log(Am./Ap)+asinh(P.K./(2*sqrt(Ap.*Am))))/h;
    else,Am=zeros(size(Ap));z0=log(P.K./Ap)/h;end
    pp=brace.normal(h-z0);pm=brace.normal(-h-z0);p0=brace.normal(-z0);
    y=disc*(eh*(Ap.*pp-Am.*pm)-P.K*p0)-.5*(disc*eh*(Ap-Am)-control);
    E(:,rep)=E(:,rep)+sum(y,2)/o.Paths;
    for aidx=1:numel(ix)
     i=ix(aidx);signw=sign(w(i));ai=S(:,i)*abs(w(i))*a0(:,i)';
     if signw>0,p0=pp;else,p0=pm;end
     d=signw*ai*eh.*p0;[~,den]=brace.normal(signw*h-z0);
     slope=h*sqrt(P.K^2+4*Ap.*Am);
     dz=-signw*ai.*exp(signw*h*z0)./slope;
     g=-signw*ai*eh.*den.*dz;
     de=disc*d./S(:,i)-.5*(disc*signw*ai*eh./S(:,i)-w(i)*exp(-P.q(i)*s));
     Ge(:,aidx,rep)=Ge(:,aidx,rep)+sum(disc*g./(P.K0*S(:,i).^2),2)/o.Paths;
     De(:,aidx,rep)=De(:,aidx,rep)+sum(de,2)/o.Paths;
    end
   end
  end
  Y(:,j)=mean(E,2);U(:,j)=std(E,0,2)/sqrt(o.Replicates);
  if ~isempty(ix),D(:,j,:)=reshape(mean(De,3),n,1,[]);G(:,j,:)=reshape(mean(Ge,3),n,1,[]);end
 end
end
end
