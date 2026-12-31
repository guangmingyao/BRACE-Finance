function ids=doptimal(V,L,Vs,Ls,k)
% Regularized graph Gram logdet gain of paired value/operator rows.
n=size(V,1);W=.03*L;sc=sqrt(mean(V.^2+W.^2,1));sc=max(sc,max(max(sc)*1e-10,1e-30));
V=V./sc/sqrt(n);W=W./sc/sqrt(n);G=V'*V+W'*W+1e-6*eye(size(V,2));
for j=1:numel(Vs),Vs{j}=Vs{j}./sc/sqrt(n);Ls{j}=.03*Ls{j}./sc/sqrt(n);end
ids=cell(size(Vs));for i=1:k
 for j=1:numel(Vs)
  U=chol((G+G')/2);a=Vs{j}/U;b=Ls{j}/U;
  aa=sum(a.^2,2);bb=sum(b.^2,2);ab=sum(a.*b,2);
  gain=log1p(aa+bb+max(aa.*bb-ab.^2,0));gain(ids{j})=-inf;
  [~,l]=max(gain);ids{j}=[ids{j},l];r=Vs{j}(l,:);s=Ls{j}(l,:);G=G+r'*r+s'*s;
 end
end
end
