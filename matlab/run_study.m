function results=run_study(study,outputDir,profile)
% Reproducible study driver. New MATLAB timings/results, never archived claims.
if nargin<1,study='validation';end
if nargin<2,outputDir=fullfile(pwd,'matlab_results');end
if nargin<3,profile='paper';end
if ~exist(outputDir,'dir'),mkdir(outputDir);end
small=strcmp(profile,'quick');
if small,paths=1024;reps=4;law='iid';base=brace.options('Rows',128,'Slabs',15,'Degree',3,'SamplingMethod',law,'ActionCap',20);
else,paths=2^16;reps=8;law='sobol';base=brace.options();end
seeds=[31021 31031 31041]; jobs={};
switch study
case 'validation'
 cases={'F1',1;'F2',8;'F2',100;'F3',8;'F3',100;'F3',500;'F4',8;'F4',50;'F4',100;'F5',8};
 if small,cases={'F1',1;'F2',8;'F3',8;'F4',8;'F5',8};seeds=seeds(1);end
 for i=1:size(cases,1)
  ss=seeds;if ~small&&any(strcmp(cases{i,1},{'F4','F5'})),ss=[644 744 844];end
  for s=ss
   o=base;o.Seed=s;P=brace.model(cases{i,1},cases{i,2});jobs(end+1,:)={P,o,'baseline'};
   if ~small&&any(strcmp(cases{i,1},{'F4','F5'})),o.Design='transport';jobs(end+1,:)={P,o,'transport'};end
  end
 end
case 'stability'
 for id={'F1','F2','F3','F4','F5'}
  d=8;if strcmp(id{1},'F1'),d=1;end
  ss=1871;Js=60;
  if any(strcmp(id{1},{'F4','F5'})),ss=[1871 1971 2071];Js=[30 60 120];end
  for seed=ss
   for J=Js
    for method={'march','global'}
     o=base;o.Seed=seed;o.Slabs=J;o.Recovery=method{1};
     jobs(end+1,:)={brace.model(id{1},d),o,sprintf('fixed_%s_%d',method{1},J)};
    end
   end
  end
 end
 for seed=[1871 1971 2071 2171 2271 2371]
  for J=[30 60 120]
   for method={'march','global'}
    o=base;o.Seed=seed;o.Slabs=J;o.Recovery=method{1};
    jobs(end+1,:)={brace.model('F4',100),o,sprintf('fixed_%s_%d',method{1},J)};
   end
   if J~=30
    o=base;o.Seed=seed;o.Slabs=J;o.Design='transport';
    jobs(end+1,:)={brace.model('F4',100),o,sprintf('transport_march_%d',J)};
   end
  end
 end
case 'ablation'
 cases={'F1',1;'F2',8;'F3',8;'F4',8;'F4',50;'F4',100;'F5',8};
 for i=1:size(cases,1)
  id=cases{i,1};d=cases{i,2};ss=644;if any(strcmp(id,{'F4','F5'})),ss=[644 744 844];end
  for seed=ss
   o=base;o.Seed=seed;P=brace.model(id,d);
   jobs(end+1,:)={P,o,'baseline'};
   q=o;q.PayoffPowers=1;q.SourcePowers=1;jobs(end+1,:)={P,q,'single'};
   q.Anchors=false;jobs(end+1,:)={P,q,'single_no_anchors'};
   if any(strcmp(id,{'F4','F5'}))
    q=o;q.PayoffPowers=0;jobs(end+1,:)={P,q,'source_only'};
    q=o;q.SourcePowers=0;jobs(end+1,:)={P,q,'payoff_only'};
    q=o;q.Anchors=false;jobs(end+1,:)={P,q,'no_anchors'};
    q=o;q.Design='transport';jobs(end+1,:)={P,q,'transport'};
   end
   if any(strcmp(id,{'F3','F4'})),q=o;q.FifthOrder=false;jobs(end+1,:)={P,q,'no_fifth'};end
  end
 end
case 'sampling'
 for seed=[1245 1345 1445]
  for design={'fixed','transport','adaptive','adaptive+transport'}
   o=base;o.Seed=seed;o.Rows=1024;o.Design=design{1};jobs(end+1,:)={brace.model('F4',100),o,design{1}};
  end
 end
case 'temporal'
 P=brace.model('F1',1);
 for method={'march','global'}
  for degree=[1 3 6]
   for J=[15 30 60 120 480]
    if J==480&&degree~=6,continue,end
    o=base;o.Seed=31021;o.Recovery=method{1};o.Degree=degree;o.Slabs=J;
    jobs(end+1,:)={P,o,sprintf('%s_p%d_J%d',method{1},degree,J)};
   end
  end
 end
case 'resolution'
 P=brace.model('F4',100);o=base;o.Rows=1024;o.Seed=1245;jobs(end+1,:)={P,o,'baseline'};
 for k=[12 24 36],q=o;q.ActionCap=k;jobs(end+1,:)={P,q,sprintf('cap%d',k)};end
 % Keep the baseline spatial construction fixed during the recovery-row study.
 [xb,xr]=brace.design(P,o);
 for n=[256 512 2048]
  q=o;q.BasisStates=xb;
  if n==2048
   extra=o;extra.Seed=o.Seed+10000000;[~,xe]=brace.design(P,extra);q.RecoveryStates=[xr;xe];
  else
   ratio=n/1024;ii=1:512*ratio;
   % Signed-basket broad blocks: 64 ordinary + four 16-point layers.
   for off=[512 768]
    ii=[ii,off+(1:64*ratio)]; %#ok<AGROW>
    for k=0:3,ii=[ii,off+64+16*k+(1:16*ratio)];end %#ok<AGROW>
    ii=[ii,off+128+(1:128*ratio)]; %#ok<AGROW>
   end
   q.RecoveryStates=xr(ii,:);
  end
  jobs(end+1,:)={P,q,sprintf('rows%d',n)};
 end
 for J=[15 30 120],q=o;q.Slabs=J;jobs(end+1,:)={P,q,sprintf('slabs%d',J)};end
 for p=[3 9],q=o;q.Degree=p;jobs(end+1,:)={P,q,sprintf('degree%d',p)};end
case 'parameters'
 for seed=seeds
  o=base;o.Seed=seed;jobs(end+1,:)={brace.model('F3',8),o,'baseline'};
  for K=[.8 1.2],jobs(end+1,:)={brace.model('F3',8,'Strike',K),o,sprintf('K%.2f',K)};end
  for v=[.75 1.25],jobs(end+1,:)={brace.model('F3',8,'VolatilityMultiplier',v),o,sprintf('vol%.2f',v)};end
  for rho=[.10 .70],jobs(end+1,:)={brace.model('F3',8,'Correlation',rho),o,sprintf('rho%.2f',rho)};end
 end
otherwise,error('Unknown study');
end
if small&&~strcmp(study,'validation'),jobs=jobs(1:min(2,size(jobs,1)),:);end
results=table;
for i=1:size(jobs,1)
 P=jobs{i,1};o=jobs{i,2};label=jobs{i,3};t=[.01 .05 .25 .5 1];n=64;if small,n=16;end
 fit=brace.fit(P,o);x=brace.sample(P,n,o.Seed+1350000,'ordinary',law);
 tic;pred=brace.predict(fit,x,t);online=toc;
 [Y,U]=brace.reference(P,x,t,'Paths',paths,'Replicates',reps,'SamplingMethod',law);
 m=brace.diagnostics(fit,x,t,Y,U);row=struct2table(m);
 row.Contract=string(P.id);row.Dimension=P.d;row.Seed=o.Seed;row.Variant=string(label);row.OnlineSeconds=online;row.RecoveryRows=size(fit.recoveryStates,1);row.BasisRows=size(fit.basisStates,1);row.Slabs=o.Slabs;row.Degree=o.Degree;
 if isempty(results),results=row;else,results=[results;row];end %#ok<AGROW>
 file=sprintf('%s_%s_%d_%d_%s.mat',study,P.id,P.d,o.Seed,label);
 save(fullfile(outputDir,file),'fit','x','t','pred','Y','U','m');
 writetable(results,fullfile(outputDir,[study '.csv']));
 disp(row);
end
end
