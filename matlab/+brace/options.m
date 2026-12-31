function o=options(varargin)
% All baseline values of the published implementation.
o=struct('Seed',31021,'Rows',1024,'Slabs',60,'Degree',6,'ActionCap',36,...
 'PayoffPowers',3,'SourcePowers',2,'FifthOrder',true,'Anchors',true,...
 'SamplingMethod','sobol','Design','fixed','Recovery','march','InterpolateMaximum',true);
assert(mod(numel(varargin),2)==0);
for j=1:2:numel(varargin)
 k=char(varargin{j});assert(isfield(o,k),'Unknown option %s',k);o.(k)=varargin{j+1};
end
assert(any(strcmp(o.Design,{'fixed','transport','adaptive','adaptive+transport'})));
assert(any(strcmp(o.Recovery,{'march','global'})));
assert(o.Rows>=128&&mod(o.Rows,128)==0&&mod(o.Slabs,15)==0&&o.Degree>=1&&o.Degree==fix(o.Degree));
assert(o.PayoffPowers>=0&&o.SourcePowers>=0&&(o.PayoffPowers+o.SourcePowers>0));
end
