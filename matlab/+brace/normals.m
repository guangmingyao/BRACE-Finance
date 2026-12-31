function z=normals(d,n,seed,method)
% Native MATLAB scrambled Sobol (Statistics Toolbox), or explicit IID mode.
if nargin<4,method='sobol';end
prev=rng;cleanup=onCleanup(@()rng(prev));rng(mod(seed,2^32-1),'twister'); %#ok<NASGU>
switch method
case 'sobol'
 assert(exist('sobolset','file')==2,'Sobol requires Statistics and Machine Learning Toolbox. Set SamplingMethod to iid for an explicitly different experiment.');
 s=scramble(sobolset(d),'MatousekAffineOwen');u=net(s,n);
 z=-sqrt(2)*erfcinv(2*min(max(u,1e-15),1-1e-15));
case 'iid',z=randn(n,d);
otherwise,error('Unknown random sequence');
end
end
