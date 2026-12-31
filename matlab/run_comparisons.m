function T=run_comparisons(id,d,seed,profile)
% Matched query grid, separately measured offline/online cost; independent reference.
if nargin<1,id='F3';end
if nargin<2,d=8;end
if nargin<3,seed=42021;end
if nargin<4,profile='paper';end
P=brace.model(id,d);o=brace.options('Seed',seed);n=64;path=[1024 4096 16384];rp=2^16;
if strcmp(profile,'quick'),o=brace.options('Seed',seed,'Rows',128,'Slabs',15,'Degree',3,'SamplingMethod','iid');n=8;path=1024;rp=2048;end
t=[.01 .05 .25 .5 1];x=brace.sample(P,n,seed+1350000,'ordinary',o.SamplingMethod);
pred={};name={};setup=[];online=[];
for des={'fixed','transport'}
 o.Design=des{1};tic;f=brace.fit(P,o);setup(end+1)=toc;
 tic;pred{end+1}=brace.predict(f,x,t);online(end+1)=toc;name{end+1}=['BRACE_' des{1}];
end
if d<=8
 for p=[3 4 5]
  tic;f=brace.polynomial(P,p,seed,4096,o.SamplingMethod);setup(end+1)=toc;
  tic;pred{end+1}=brace.polypredict(f,x,t);online(end+1)=toc;name{end+1}=sprintf('Hermite%d',p);
 end
end
methods={'MC','RQMC'};if any(strcmp(id,{'F3','F4'})),methods{end+1}='conditional';end
if strcmp(id,'F5'),methods{end+1}='maxGHGL';end
for m=methods
 budgets=path;if strcmp(m{1},'maxGHGL'),budgets=24;end
 for N=budgets
  if strcmp(o.SamplingMethod,'iid')&&~strcmp(m{1},'MC'),continue,end
  setup(end+1)=0;tic;pred{end+1}=brace.direct(P,x,t,m{1},N,4,seed+10000);online(end+1)=toc;
  name{end+1}=sprintf('%s_%d',m{1},N);
 end
end
[Y,U]=brace.reference(P,x,t,'Paths',rp,'Replicates',8,'Seed',seed+20000,'SamplingMethod',o.SamplingMethod);
err=cellfun(@(y)norm(y-Y,'fro')/norm(Y,'fro'),pred);
T=table(string(name(:)),err(:),setup(:),online(:),setup(:)+online(:),...
 'VariableNames',{'Method','RelativeRMS','OfflineSeconds','OnlineSeconds','TotalSeconds'});
disp(T);fprintf('Independent reference uncertainty %.4g\n',norm(U,'fro')/norm(Y,'fro'));
end
