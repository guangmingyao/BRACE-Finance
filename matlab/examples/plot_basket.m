% 8D two-group slice in the manuscript spirit (fresh MATLAB fit).
% Set id to F2, F3, F4; for F5 use first two varying assets.
id='F3';r=run_example(id,8,'paper');P=r.fit.model;
s=linspace(.8,1.4,31);[A,B]=meshgrid(s,s);
if strcmp(id,'F5')
 x=log([A(:),B(:),ones(numel(A),6)]);
else
 x=log([repmat(A(:),1,4),repmat(B(:),1,4)]);
end
v=brace.predict(r.fit,x,.25);ref=brace.reference(P,x,.25,'Paths',2^14,'Replicates',8);
figure;tiledlayout(1,3);nexttile;contourf(A,B,reshape(ref,size(A)),20);colorbar;title('Reference');
nexttile;contourf(A,B,reshape(v,size(A)),20);colorbar;title('BRACE-Finance');
nexttile;contourf(A,B,reshape(v-ref,size(A)),20);colorbar;title('Signed error');
