function result=run_standardized_timing(id,d,seed,design,outputDir)
% Native fresh BRACE fit on the archived 320-query workload.
% Native timings are new, not the Python timings printed in the manuscript.
if nargin<4,design='fixed';end
if nargin<5,outputDir=fullfile(pwd,'matlab_results');end
root=fileparts(mfilename('fullpath'));
file=fullfile(root,'benchmarks','standardized_timing',sprintf('%s_d%d_%d_prices.mat',id,d,seed));
a=load(file);P=brace.model(id,d);
setup=tic;fit=brace.fit(P,'Seed',seed,'Design',design);setupSeconds=toc(setup);
evaluation=tic;pred=brace.predict(fit,a.x,a.t(:)');evaluationSeconds=toc(evaluation);
e=pred-a.Y;referenceNorm=sqrt(mean(a.Y(:).^2));
result=struct('benchmark',id,'dimension',d,'seed',seed,'design',design,'rank',size(fit.C,2),...
    'setupSeconds',setupSeconds,'evaluationSeconds',evaluationSeconds,'totalSeconds',setupSeconds+evaluationSeconds,...
    'relativeRMS',sqrt(mean(e(:).^2))/referenceNorm,'referenceUncertainty',sqrt(mean(a.U(:).^2))/referenceNorm);
if ~exist(outputDir,'dir'),mkdir(outputDir);end
dest=fullfile(outputDir,sprintf('timing_%s_d%d_%d_%s.mat',id,d,seed,design));
assert(~isfile(dest),'Choose a new output folder to preserve earlier results.');
save(dest,'result','fit','pred','a');
disp(result);
end
