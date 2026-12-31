function [g,B,Q]=geometry(P,x,theta,ix)
if nargin<3,theta=[];end
if nargin<4,ix=[];end
n=size(x,1); k=P.r-P.q;
switch P.id
case {'F1','F2'}
 v=exp(x*P.w');q=P.w*P.C*P.w';b=P.b*P.w'+.5*q;
 s=brace.Jet(v,v.*P.w,b*v,P,ix,v.*P.w(ix).^2);
 g=s-P.K;B=b*s;Q=q*(s*s);
case {'F3','F4'}
 v=exp(x).*P.w;cv=v.*P.v+(v*P.a').*P.a;
 g=brace.Jet(sum(v,2)-P.K,v,v*k',P,ix,v(:,ix));
 B=brace.Jet(v*k',v.*k,v*(k.^2)',P,ix,v(:,ix).*k(ix));
 % sum_ij v_i C_ij^2 v_j, using structure, no d^2 per state
 c2=(v*(P.a.^2)').^2+(v.^2)*(P.v.^2+2*P.v.*P.a.^2)';
 q=sum(v.*cv,2);Q=brace.Jet(q,2*v.*cv,2*sum(v.*cv.*k,2)+c2,P,ix,...
  2*v(:,ix).*cv(:,ix)+2*v(:,ix).^2.*P.vol(ix).^2);
case 'F5'
 assert(~isempty(theta)&&theta>0,'Smooth maximum needs theta');
 s=exp(x);ss=s/theta;mx=max(ss,[],2);zz=sum(exp(ss-mx),2);
 % Stable softmax, derivatives of smooth maximum.
 alpha=exp(ss-mx)./zz;v=alpha.*s;
 q=brace.cross(P,v,v);bv=v*k'+.5*((alpha.*s.^2)*(P.vol.^2)'-q)/theta;
 gv=theta*(mx+log(zz))-P.K;
 gh=v(:,ix)+(v(:,ix).*s(:,ix)-v(:,ix).^2)/theta;
 g=brace.Jet(gv,v,bv,P,ix,gh);
 % Build v_i=alpha_i*s_i using analytic jets, with log alpha evaluated stably.
 vv=cell(1,P.d);ssj=vv;
 for i=1:P.d
  dg=zeros(n,P.d);dg(:,i)=s(:,i);
  hj=s(:,i).*(ix==i);
  si=brace.Jet(s(:,i),dg,k(i)*s(:,i),P,ix,hj);ssj{i}=si;
  lij=(si-g-P.K)/theta;
  % replace values by stable log-softmax, retaining exact derivatives
  lij.v=ss(:,i)-mx-log(zz);
  vv{i}=exp(lij).*si;
 end
 zero=g.constant(0);B0=zero;C0=zero;Q=zero;A0=zero;
 for i=1:P.d
  B0=B0+k(i)*vv{i};C0=C0+P.vol(i)^2*(vv{i}.*ssj{i});
  A0=A0+P.a(i)*vv{i};Q=Q+P.v(i)*(vv{i}.*vv{i});
 end
 Q=Q+A0.*A0;B=B0+.5/theta*(C0-Q);
end
end
