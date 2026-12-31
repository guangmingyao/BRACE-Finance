function J=cumulants(P,x,s,ix)
% Exact grouped cumulant jets to order five. Law of total cumulance,
% common-factor connected graphs; repeated indices and signed powers kept.
% Evaluation uses grouped power sums, not a d^5 tensor.
if nargin<4,ix=[];end
assert(any(strcmp(P.id,{'F3','F4'})));
n=size(x,1);[pairs,~,grp]=unique([P.a(:),P.v(:)],'rows');G=size(pairs,1);
ind=sparse(1:P.d,grp,1,P.d,G);y=exp(x+s*(P.r-P.q)).*P.w;
pv=cell(10,1);S=pv;for j=1:10,pv{j}=y.^j;S{j}=pv{j}*ind;end
V=zeros(n,5*G);A=V;Common=V;
for j=1:5
 ids=(j-1)*G+(1:G);V(:,ids)=S{j};
 A(:,ids)=(pv{j}.*(j*P.b+.5*j^2*P.vol.^2))*ind;
 Common(:,ids)=j*S{j}.*pairs(:,1)';
end
terms=coefficients(s,pairs);
J=cell(1,5);
for k=1:5
 F=zeros(n,1);D=zeros(n,5*G);Ac=F;hc=zeros(n,numel(ix));
 for t=1:numel(terms{k})
  M=terms{k}{t};p=M.p;g=M.g;c=M.c;slots=numel(p);idx=(p-1)*G+g;
  for st=1:128:numel(c)
   ii=st:min(numel(c),st+127);ids=idx(ii,:);gg=g(ii,:);cf=c(ii)';
   m=numel(ii);f=ones(n,m);
   for j=1:slots,f=f.*V(:,ids(:,j));end
   F=F+f*cf';
   for j=1:slots
    a=ones(n,m);
    for l=1:slots,if l~=j,a=a.*V(:,ids(:,l));end,end
    D=D+(a.*cf)*sparse(1:m,ids(:,j)',ones(1,m),m,5*G);
    for l=j+1:slots
     b=ones(n,m);
     for u=1:slots,if u~=j&&u~=l,b=b.*V(:,ids(:,u));end,end
     b=b.*cf;
     cov=Common(:,ids(:,j)).*Common(:,ids(:,l));
     same=gg(:,j)==gg(:,l);
     if any(same)
      gr=gg(same,j);
      cov(:,same)=cov(:,same)+p(j)*p(l)*S{p(j)+p(l)}(:,gr).*pairs(gr,2)';
     end
     Ac=Ac+sum(b.*cov,2);
     for aidx=1:numel(ix)
      asset=ix(aidx);mask=same & gg(:,j)==grp(asset);
      if any(mask),hc(:,aidx)=hc(:,aidx)+2*p(j)*p(l)*pv{p(j)+p(l)}(:,asset).*sum(b(:,mask),2);end
     end
    end
   end
  end
 end
 gg=zeros(n,P.d);hh=hc;
 for j=1:k
  d=D(:,(j-1)*G+grp');gg=gg+j*d.*pv{j};
  hh=hh+j^2*d(:,ix).*pv{j}(:,ix);
 end
 J{k}=brace.Jet(F,gg,sum(D.*A,2)+Ac,P,ix,hh);
end
end

function terms=coefficients(s,pairs)
% Cache repeated model and scale across batches.
persistent memo
if isempty(memo),memo=containers.Map('KeyType','char','ValueType','any');end
key=sprintf('%.17g,',[s;pairs(:)]);if isKey(memo,key),terms=memo(key);return,end
G=size(pairs,1);terms=cell(1,5);
for k=1:5
 list=iparts(k,1);T={};
 for j=1:numel(list)
  p=list{j};m=numel(p);q=cell(1,m);[q{:}]=ndgrid(1:G);
  g=zeros(G^m,m);for i=1:m,g(:,i)=q{i}(:);end
  good=true(size(g,1),1);
  for i=2:m,if p(i)==p(i-1),good=good & g(:,i)>=g(:,i-1);end,end
  g=g(good,:);N=size(g,1);
  % Multiplicity of the set partitions and equivalent group permutations.
  mult=factorial(k);
  for z=unique(p),cnt=sum(p==z);mult=mult/(factorial(z)^cnt*factorial(cnt));end
  c=mult*ones(N,1);
  for i=1:m
   a=pairs(g(:,i),1);v=pairs(g(:,i),2);
   c=c.*connected_scalar(p(i),expm1(s*v)).*exp(.5*s*a.^2*p(i)*(p(i)-1));
  end
  if m>1
   [edges,masks]=graphs(m);f=zeros(N,size(edges,1));
   for i=1:size(edges,1)
    a=edges(i,1);b=edges(i,2);
    f(:,i)=expm1(s*p(a)*p(b)*pairs(g(:,a),1).*pairs(g(:,b),1));
   end
   z=zeros(N,1);
   for i=1:numel(masks),z=z+prod(f(:,masks{i}),2);end
   c=c.*z;
  end
  % Sorted identical-size slots account for permutations via multinomial.
  for z=unique(p)
   slots=find(p==z);if numel(slots)==1,continue,end
   perm=factorial(numel(slots))*ones(N,1);
   for i=1:G,perm=perm./factorial(sum(g(:,slots)==i,2));end
   c=c.*perm;
  end
  good=c~=0;T{end+1}=struct('p',p,'g',g(good,:),'c',c(good)); %#ok<AGROW>
 end
 terms{k}=T;
end
if memo.Count>48,memo=containers.Map('KeyType','char','ValueType','any');end
memo(key)=terms;
end

function z=connected_scalar(k,M)
if k==1,z=ones(size(M));return,end
[~,masks]=graphs(k);cnt=zeros(1,k*(k-1)/2);
for j=1:numel(masks),cnt(numel(masks{j}))=cnt(numel(masks{j}))+1;end
z=zeros(size(M));for j=find(cnt),z=z+cnt(j)*M.^j;end
end

function [e,masks]=graphs(k)
persistent E MASK
if isempty(E),E=cell(1,5);MASK=cell(1,5);end
if ~isempty(MASK{k}),e=E{k};masks=MASK{k};return,end
e=nchoosek(1:k,2);masks={};
for code=1:2^size(e,1)-1
 j=find(bitget(code,1:size(e,1)));if numel(j)<k-1,continue,end
 seen=false(1,k);seen(1)=true;
 for l=1:k
  for i=j
   a=e(i,1);b=e(i,2);if seen(a)||seen(b),seen([a b])=true;end
  end
 end
 if all(seen),masks{end+1}=j;end %#ok<AGROW>
end
E{k}=e;MASK{k}=masks;
end

function out=iparts(k,lo)
if k==0,out={[]};return,end
out={};for i=lo:k
 tails=iparts(k-i,i);
 for j=1:numel(tails),out{end+1}=[i,tails{j}];end %#ok<AGROW>
end
end
