function [Y,R,Delta,Gamma]=predict(fit,x,t,ix)
% Prices normalized by K0, residual, optional analytical spot Greeks.
% Gamma returned in ORIGINAL currency coordinates. Positive times for Greeks.
if nargin<4,ix=[];end
P=fit.model;t=t(:)';if ~isempty(ix),assert(all(t>0),'Greeks require positive times');end
[V,L,~,D,H]=brace.bank(P,x,ix);[ell,Rl,g,h]=brace.lift(P,x,t,.75,ix);
[z,dz]=brace.trajectory(fit.solution,t);coef=fit.C*z;
Y=ell+V*coef;R=Rl+V*(fit.C*dz)+L*coef;
Delta=[];Gamma=[];
if ~isempty(ix)
 for j=1:numel(ix)
  d=reshape(D(:,j,:),size(x,1),[])*coef+g(:,:,j);
  hh=reshape(H(:,j,:),size(x,1),[])*coef+h(:,:,j);
  Delta(:,:,j)=d./exp(x(:,ix(j)));Gamma(:,:,j)=(hh-d)./(P.K0*exp(2*x(:,ix(j)))); %#ok<AGROW>
 end
end
end
