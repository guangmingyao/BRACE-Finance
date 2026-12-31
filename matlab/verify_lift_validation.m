function verify_lift_validation(checkNative)
% Recompute the lift-only and full Python price errors on the archived grids.
% Optional true: evaluate the independent native MATLAB lift on these grids.
% Native results are not the numbers reported in the manuscript.
if nargin<1,checkNative=false;end
root=fileparts(mfilename('fullpath'));
folder=fullfile(root,'benchmarks','lift_validation');
rows=readtable(fullfile(folder,'lift_only_trials.csv'),'TextType','string');
assert(height(rows)==60);
for j=1:height(rows)
 r=rows(j,:); law='fixed';
 if r.grid=="narrow",law='narrow';end
 name=sprintf('%s_d%d_%d_%s.mat',char(r.case),r.dimension,r.seed,law);
 a=load(fullfile(folder,name));
 den=sqrt(mean(a.Y(:).^2));
 e=a.ell-a.Y; el=sqrt(mean(e(:).^2))/den;
 e=a.full-a.Y; ec=sqrt(mean(e(:).^2))/den;
 assert(abs(el-r.lift_relative_rms)<1e-12+1e-9*abs(el));
 assert(abs(ec-r.brace_rel_rms)<1e-12+1e-9*abs(ec));
 if checkNative
   P=brace.model(char(r.case),r.dimension);
   y=brace.lift(P,a.x,a.t,.75);
   assert(isequal(size(y),size(a.ell)) && all(isfinite(y(:))));
   mismatch=norm(y(:)-a.ell(:))/max(1,norm(a.ell(:)));
   fprintf('%s: native/Python lift difference %.6g\n',name,mismatch);
   assert(mismatch<=2e-8,'Native lift differs from Python archive');
 end
end
fprintf('Verified %d archived Python lift and full-recovery groups.\n',height(rows));
end
