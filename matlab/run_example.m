function result=run_example(id,d,profile,seed)
% Run one complete native MATLAB example. 'paper' uses manuscript budget.
% 'quick' is lower-cost smoke test, not a published result.
if nargin<1,id='F1';end
if nargin<2,d=1;end
if nargin<3,profile='quick';end
if nargin<4,seed=31021;end
P=brace.model(id,d);
if strcmp(profile,'quick')
 o=brace.options('Rows',128,'Slabs',15,'Degree',3,'Seed',seed,'ActionCap',20,'SamplingMethod','iid');
 paths=1024;reps=4;n=16;
elseif strcmp(profile,'paper')
 o=brace.options('Seed',seed);paths=2^16;reps=8;n=128;if d>8,n=64;end
else,error('profile must be quick or paper');
end
fit=brace.fit(P,o);x=brace.sample(P,n,seed+1350000,'ordinary',o.SamplingMethod);
t=[0 1e-4 .001 .005 .01 .05 .25 .5 1];
% Reference generation only after numerical fit/prediction have been frozen.
tic;pred=brace.predict(fit,x,t);evaluationSeconds=toc;
[Y,U]=brace.reference(P,x,t,'Paths',paths,'Replicates',reps,'Seed',751001,'SamplingMethod',o.SamplingMethod);
j=[5 6 7 8 9];m=brace.diagnostics(fit,x,t(j),Y(:,j),U(:,j));
[m.traceDefect,m.evaluationSeconds]=deal(max(abs(pred(:,1)-brace.payoff(P,x))),evaluationSeconds);
result=struct('fit',fit,'x',x,'t',t,'prediction',pred,'reference',Y,'uncertainty',U,'metrics',m);
disp(m);
end
