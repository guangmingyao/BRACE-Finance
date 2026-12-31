function run_tests(profile)
% Run from MATLAB. Includes all five payoff/operator/lift comparisons and
% 500D feature checks against frozen independently generated Python values.
if nargin<1,profile='fixtures';end
root=fileparts(mfilename('fullpath'));addpath(root);
files={'F1_1D','F2_8D','F3_8D','F4_8D','F5_8D','F3_500D'};
cases={'F1','F2','F3','F4','F5','F3'};dims=[1 8 8 8 8 500];
for i=1:numel(files)
 a=load(fullfile(root,'fixtures',[files{i} '.mat']));P=brace.model(cases{i},dims(i));x=a.x;ix=a.assets;
 check(P.C,a.C,1e-12,'covariance');check(P.b,a.b,1e-12,'drift');
 check(brace.payoff(P,x),a.payoff(:),1e-12,'payoff');
 [v,l,~,d,h]=brace.bank(P,x,ix);
 check(v,a.V,2e-7,'bank value');check(l,a.L,2e-6,'full operator');
 check(d,a.D,2e-6,'bank gradient');check(h,a.H,2e-6,'bank log Hessian');
 [ell,R,g,hh]=brace.lift(P,x,a.t,.75,ix);
 check(ell,a.ell,2e-8,'lift');check(R,a.R,2e-6,'lift residual');
 scale=reshape(exp(x(:,ix)),size(x,1),1,numel(ix));
 check(g./scale,a.delta,2e-6,'lift Delta');
 check((hh-g)./(P.K0*scale.^2),a.gamma,2e-6,'lift Gamma');
 if isfield(a,'reference'),check(brace.reference(P,x,a.t),a.reference,1e-11,'closed form');end
 fprintf('PASS %s\n',files{i});
end
a=load(fullfile(root,'fixtures','F1_recovery.mat'));
for method={'march','global'}
 z=brace.recover(a.V,a.L,a.F,a.mesh,6,method{1});
 assert(z.continuity<1e-9&&all(z.trace(:,1)==0));
 pred=a.ell+a.phiQ*brace.trajectory(z,a.t);
 if strcmp(method{1},'march'),expected=a.march;marchObj=z.objective;else,expected=a.globalPrice;assert(z.objective<=marchObj*(1+1e-6)+1e-10);end
 check(pred,expected,5e-7,['recovery ' method{1}]);
 fprintf('PASS fixed-space %s recovery\n',method{1});
end
if strcmp(profile,'full')
 % Rebuild the full 1D space from the actual Python training states.
 P=brace.model('F1',1);o=brace.options();o.BasisStates=a.x;o.RecoveryStates=a.x;
 f=brace.fit(P,o);v=brace.predict(f,a.xq,a.t);
 assert(f.info.Rank<=39);assert(norm(v-a.reference,'fro')/norm(a.reference,'fro')<1e-3);
 fprintf('PASS full F1 fit on frozen states\n');
end
fprintf('MATLAB test suite completed (%s).\n',profile);
end
function check(x,y,tol,label)
assert(isequal(size(x),size(y)),'Shape mismatch: %s',label);
assert(all(isfinite(x(:))),'Nonfinite: %s',label);
err=norm(x(:)-y(:))/max(norm(y(:)),1);
assert(err<=tol,'%s: mismatch %.6g (tolerance %.6g)',label,err,tol);
end
