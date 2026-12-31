function m=diagnostics(fit,x,t,Y,U)
% Relative Frobenius price RMS, projection and recovery gap, true residual probe.
if nargin<5,U=zeros(size(Y));end
[pred,R]=brace.predict(fit,x,t);P=fit.model;v=brace.bank(P,x);Phi=v*fit.C;ell=brace.lift(P,x,t);
sel=t>0;Y=Y(:,sel);Z=Y-ell(:,sel);W=pred(:,sel)-ell(:,sel);
[Q,S,~]=svd(Phi,'econ');s=diag(S);Q=Q(:,s>s(1)*1e-11);
den=norm(Y,'fro');assert(den>0,'Zero reference norm');
m.price=norm(W-Z,'fro')/den;m.projection=norm(Z-Q*(Q'*Z),'fro')/den;
m.recovery=norm(W-Q*(Q'*Z),'fro')/den;m.identityDefect=m.price^2-m.projection^2-m.recovery^2;
m.referenceUncertainty=norm(U(:,sel),'fro')/den;m.absoluteResidualRMS=sqrt(mean(R(:,sel).^2,'all'));
m.rank=fit.info.Rank;m.continuity=fit.solution.continuity;m.setupSeconds=fit.setupSeconds;
if any(t==0),m.traceDefect=max(abs(pred(:,t==0)-brace.payoff(P,x)),[],'all');end
end
