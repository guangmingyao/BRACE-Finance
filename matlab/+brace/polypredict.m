function y=polypredict(fit,x,t)
P=fit.model;n=size(x,1);t=t(:)';y=zeros(n,numel(t));p=fit.degree;
for k=1:numel(t)
 m=((x+t(k)*P.b)*fit.Q)./fit.scale;v=t(k)*fit.lambda./fit.scale.^2;
 H=ones(n,P.d,p+1);if p>=1,H(:,:,2)=m;end
 for j=1:p-1,H(:,:,j+2)=(m.*H(:,:,j+1)+sqrt(j)*(v-1).*H(:,:,j))/sqrt(j+1);end
 M=ones(n,size(fit.alpha,1));
 for i=1:P.d,for a=0:p,ids=fit.alpha(:,i)==a;M(:,ids)=M(:,ids).*H(:,i,a+1);end,end
 y(:,k)=exp(-P.r*t(k))*M*fit.c;
end
end
