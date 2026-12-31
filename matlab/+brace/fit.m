function fit=fit(P,varargin)
% Native, reference-free BRACE-Finance fit.
% Accept externally supplied exact states by passing a struct o containing
% BasisStates and RecoveryStates (for cross-language replay).
if numel(varargin)==1&&isstruct(varargin{1}),o=varargin{1};else,o=brace.options(varargin{:});end
tic;
if isfield(o,'BasisStates'),xb=o.BasisStates;xr=o.RecoveryStates;else,[xb,xr]=brace.design(P,o);end
[V,L,labels]=brace.bank(P,xb);
[C,info]=brace.basis(P,xb,V,L,labels,o);
if isequal(xr,xb),VR=V*C;LR=L*C;else,[v,l]=brace.bank(P,xr);VR=v*C;LR=l*C;end
mesh=brace.mesh(o.Slabs,P.T);[q,~]=brace.quadrature(max(12,2*o.Degree+2),'legendre');
tt=reshape(mesh(1:end-1)+((q+1)/2).*diff(mesh),1,[]);
F=brace.source(P,xr,tt,o);sol=brace.recover(VR,LR,F,mesh,o.Degree,o.Recovery);
fit=struct('model',P,'options',o,'C',C,'info',info,'solution',sol,...
 'basisStates',xb,'recoveryStates',xr,'setupSeconds',toc);
end
