function F=source(P,x,t,o)
% Known lifted source, with scaled log-time interpolation for F5.
if ~strcmp(P.id,'F5')||~o.InterpolateMaximum
 [~,R]=brace.lift(P,x,t);F=-R;return
end
edges=2.^(-20:0);n=(1-cos(pi*(0:5)/5))/2;w=(-1).^(0:5);w([1 end])=w([1 end])/2;
xp=brace.sample(P,32,o.Seed+1400000,'interface',o.SamplingMethod);
score=zeros(1,numel(edges)-1);
for j=1:numel(score)
 a=edges(j);b=edges(j+1);tt=a*(b/a).^n;
 [~,R]=brace.lift(P,xp,tt);v=-R.*sqrt(tt);
 qp=[.19 .63];ts=a*(b/a).^qp;[~,R]=brace.lift(P,xp,ts);Y=-R.*sqrt(ts);
 Yp=[bary(qp(1),n,w,v),bary(qp(2),n,w,v)];
 score(j)=sqrt(mean((Yp(:)-Y(:)).^2))/max(sqrt(mean(Y(:).^2)),1e-7);
end
[~,i]=sort(score,'descend');i=i(1:min(4,numel(i)));i=i(score(i)>.01);
edges=sort([edges,sqrt(edges(i).*edges(i+1))]);
F=zeros(size(x,1),numel(t));
for j=1:numel(edges)-1
 a=edges(j);b=edges(j+1);tt=a*(b/a).^n;
 ids=find(t>=a & (t<b|j==numel(edges)-1));
 if isempty(ids),continue,end
 [~,R]=brace.lift(P,x,tt);v=-R.*sqrt(tt);
 for k=ids,F(:,k)=bary(log(t(k)/a)/log(b/a),n,w,v)/sqrt(t(k));end
end
ids=find(t<edges(1));if ~isempty(ids),[~,R]=brace.lift(P,x,t(ids));F(:,ids)=-R;end
end
function f=bary(q,n,w,v)
dx=q-n;[e,j]=min(abs(dx));if e<1e-13,f=v(:,j);else,a=w./dx;f=v*a'/sum(a);end
end
