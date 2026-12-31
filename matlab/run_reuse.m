function T=run_reuse(seed)
% Measured three-batch workload from the manuscript, new MATLAB timing.
if nargin<1,seed=42021;end
P=brace.model('F4',100);o=brace.options('Seed',seed,'Design','transport');
t=[.01 .05 .25 .5 1];xb=cell(1,3);for j=1:3,xb{j}=brace.sample(P,32,seed+50000+j,'ordinary','sobol');end
pred=cell(3,3);off=zeros(3,1);on=off;
tic;f=brace.fit(P,o);off(1)=toc;
for j=1:3,tic;pred{1,j}=brace.predict(f,xb{j},t);on(1)=on(1)+toc;end
for k=2:3
 for j=1:3
  tic;v=zeros(32,numel(t));for l=1:numel(t),v(:,l)=brace.direct(P,xb{j},t(l),'conditional',2^(8+2*k),4,seed+100000+100*j+l);end;pred{k,j}=v;on(k)=on(k)+toc;
 end
end
Z=cell(1,3);for j=1:3,v=zeros(32,numel(t));for l=1:numel(t),v(:,l)=brace.reference(P,xb{j},t(l),'Paths',2^15,'Replicates',8,'Seed',seed+200000+100*j+l);end;Z{j}=v;end
Y=vertcat(Z{:});err=zeros(3,1);
for k=1:3,err(k)=norm(vertcat(pred{k,:})-Y,'fro')/norm(Y,'fro');end
T=table(["BRACE_transport";"Conditional_4096";"Conditional_16384"],err,off,on,off+on,...
 'VariableNames',{'Method','RelativeRMS','OfflineSeconds','OnlineSeconds','TotalSeconds'});
disp(T);
end
