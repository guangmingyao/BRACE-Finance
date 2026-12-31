classdef Jet
% Analytic values, full log-gradient, undiscounted generator, selected
% diagonal log-Hessians. Product and chain rule use the FULL covariance.
properties
 v
 g
 a
 h
 P
 ix
end
methods
 function J=Jet(v,g,a,P,ix,h)
  if nargin==0,return,end
  J.v=v;J.g=g;J.a=a;J.P=P;J.ix=ix;
  if nargin<6,h=zeros(numel(v),numel(ix));end
  J.h=h;
 end
 function J=constant(x,c)
  if isscalar(c),c=repmat(c,size(x.v));end
  J=brace.Jet(c,zeros(size(x.g)),zeros(size(x.a)),x.P,x.ix,zeros(size(x.h)));
 end
 function z=plus(x,y)
  if ~isa(x,'brace.Jet'),z=plus(y,x);return,end
  if ~isa(y,'brace.Jet'),z=brace.Jet(x.v+y,x.g,x.a,x.P,x.ix,x.h);return,end
  z=brace.Jet(x.v+y.v,x.g+y.g,x.a+y.a,x.P,x.ix,x.h+y.h);
 end
 function z=uminus(x),z=x.*(-1);end
 function z=minus(x,y),z=x+(-y);end
 function z=times(x,y)
  if ~isa(x,'brace.Jet'),z=times(y,x);return,end
  if ~isa(y,'brace.Jet'),z=brace.Jet(x.v.*y,x.g.*y,x.a.*y,x.P,x.ix,x.h.*y);return,end
  z=brace.Jet(x.v.*y.v,x.g.*y.v+y.g.*x.v,...
      x.a.*y.v+y.a.*x.v+brace.cross(x.P,x.g,y.g),x.P,x.ix,...
      x.h.*y.v+y.h.*x.v+2*x.g(:,x.ix).*y.g(:,x.ix));
 end
 function z=mtimes(x,y),z=times(x,y);end
 function z=unary(x,v,d1,d2)
  z=brace.Jet(v,x.g.*d1,d1.*x.a+.5*d2.*brace.cross(x.P,x.g,x.g),...
      x.P,x.ix,x.h.*d1+d2.*x.g(:,x.ix).^2);
 end
 function z=inv(x),z=x.unary(1./x.v,-1./x.v.^2,2./x.v.^3);end
 function z=rdivide(x,y)
  if isa(y,'brace.Jet'),z=x.*inv(y);else,z=x.*(1./y);end
 end
 function z=mrdivide(x,y),z=rdivide(x,y);end
 function z=power(x,k)
  if k==0,z=x.constant(1);elseif k==1,z=x;
  else,z=x.unary(x.v.^k,k*x.v.^(k-1),k*(k-1)*x.v.^(k-2));end
 end
 function z=mpower(x,k),z=power(x,k);end
 function z=sqrt(x),v=sqrt(x.v);z=x.unary(v,.5./v,-.25./v.^3);end
 function z=log(x),z=x.unary(log(x.v),1./x.v,-1./x.v.^2);end
 function z=exp(x),v=exp(x.v);z=x.unary(v,v,v);end
 function z=cdf(x),[F,f]=brace.normal(x.v);z=x.unary(F,f,-x.v.*f);end
 function z=pdf(x),[~,f]=brace.normal(x.v);z=x.unary(f,-x.v.*f,(x.v.^2-1).*f);end
end
end
