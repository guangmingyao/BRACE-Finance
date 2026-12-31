function x=sample(P,n,seed,kind,method)
% Model-only stratified samples. Offsets and block sizes match the paper.
if nargin<4,kind='ordinary';end
if nargin<5,method='sobol';end
switch kind
case 'ordinary'
 z=brace.normals(P.d+1,n,seed,method);x=.2*z(:,1)+.2*z(:,2:end);
case 'transport'
 z=brace.normals(P.d,n,seed,method);x=P.T*P.b+z*chol(P.Sigma+P.T*P.C);
case 'interface'
 assert(mod(n,16)==0);
 maxcase=strcmp(P.id,'F5');mass=.5-.25*maxcase;
 x=brace.sample(P,n/2,seed,'ordinary',method);
 scales=[.0005 .005 .05 .5];
 for j=1:4
  raw=brace.sample(P,n*mass/4,seed+100+j,'ordinary',method);
  x=[x;layer(P,raw,scales(j),.035)]; %#ok<AGROW>
 end
 if maxcase
  raw=brace.sample(P,n/4,seed+203,'ordinary',method);
  prev=rng;cleanup=onCleanup(@()rng(prev));rng(seed+204,'twister'); %#ok<NASGU>
  pairs=nchoosek(1:P.d,2);ids=randi(size(pairs,1),n/4,1);
  for j=1:size(raw,1)
   i=pairs(ids(j),1);k=pairs(ids(j),2);
   delta=(.15-1)*(raw(j,i)-raw(j,k))/2;
   raw(j,i)=raw(j,i)+delta;raw(j,k)=raw(j,k)-delta;
  end
  x=[x;raw];
 end
case 'narrow'
 raw=brace.sample(P,n,seed,'ordinary',method);
 if ~strcmp(P.id,'F5'),x=layer(P,raw,.0001,0);return,end
 prev=rng;cleanup=onCleanup(@()rng(prev));rng(seed+13,'twister'); %#ok<NASGU>
 [~,o]=sort(raw,2);
 for j=1:n
  i=o(j,end);k=o(j,end-1);m=(raw(j,i)+raw(j,k))/2;
  gap=.006*rand-.003;raw(j,i)=m+gap/2;raw(j,k)=m-gap/2;
  oth=setdiff(1:P.d,[i k]);raw(j,oth)=min(raw(j,oth),min(raw(j,[i k]))-.0001);
  if j<=n/2,desired=log(P.K)+.006*rand-.003;else,desired=log(P.K)+.04+.16*rand;end
  raw(j,:)=raw(j,:)+desired-max(raw(j,:));
 end
 x=raw;
otherwise,error('Unknown spatial sample type');
end
end
function x=layer(P,raw,t,floor0)
v=ones(P.d,1);if strcmp(P.id,'F4'),v=sign(P.w(:));end
v=v/sqrt(v'*P.Sigma*v);u=(P.Sigma*v)';z=raw*v;y=raw-z*u;yy=y+t*P.b;
switch P.id
case 'F4'
 pos=P.w>0;neg=~pos;A=exp(yy(:,pos))*P.w(pos)';B=-exp(yy(:,neg))*P.w(neg)';
 c=(.5*log(B./A)+asinh(P.K./(2*sqrt(A.*B))))/u(1);
 g=exp(yy+c*u).*P.w;
case {'F1','F2'}
 c=(log(P.K)-yy*P.w')/u(1);
 g=repmat(P.K*P.w,size(raw,1),1);
case 'F3'
 c=(log(P.K)-log(exp(yy)*P.w'))/u(1);g=exp(yy+c*u).*P.w;
case 'F5'
 c=(log(P.K)-max(yy,[],2))/u(1);
 g=zeros(size(raw));[~,idx]=max(yy+c*u,[],2);
 g(sub2ind(size(g),(1:size(g,1))',idx))=P.K;
end
sig=sqrt(floor0^2+t*brace.cross(P,g,g)./(g*u').^2);
x=y+(c+sig.*z)*u;
end
