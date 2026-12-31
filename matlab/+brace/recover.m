function sol=recover(V,L,F,mesh,p,mode)
% Simultaneous coefficients on each slab, never time-difference stepping.
% F is N by (nq*J), ordered time quadrature nodes within each slab.
n=size(V,1);r=size(V,2);J=numel(mesh)-1;
nq=max(12,2*p+2);[q,w]=brace.quadrature(nq,'legendre');q=(q+1)/2;w=w/2;
[T,D]=brace.timebasis(q,p);endpt=brace.timebasis(1,p)';
[U,R]=qr([V,L]/sqrt(n),0);A=R(:,1:r);B=R(:,r+1:end);
assert(size(F,2)==nq*J&&size(F,1)==n);
Fproj=U'*F/sqrt(n);K=kron(sqrt(w),B);E=kron(endpt',eye(r));
trace=zeros(r,J+1);coeff=zeros(r,p,J);
cache=containers.Map('KeyType','char','ValueType','any');
gain=NaN(1,J);prefix=gain;valGain=gain;valPrefix=gain;
if strcmp(mode,'march')
 [Qv,Rv]=qr(A,0);rankA=rank(A);Wr=zeros(r);Htot=eye(r);
 for j=1:J
  dt=mesh(j+1)-mesh(j);key=sprintf('%.15g',dt);
  if isKey(cache,key),S=cache(key);else
   M=kron(sqrt(w).*D/dt,A)+kron(sqrt(w).*T,B);
   [X,U0]=brace.pinv_scaled(M,1e-12);S={X,U0};cache(key)=S;
  end
  X=S{1};U0=S{2};b=Fproj(:,(j-1)*nq+(1:nq))-B*trace(:,j);
  c=X*(U0' * reshape(b.*sqrt(w)',[],1));coeff(:,:,j)=reshape(c,r,p);
  trace(:,j+1)=trace(:,j)+E*c;
  % Exact gain of implemented algebraic update, including SVD truncation.
  H=eye(r)-E*X*(U0'*K);G=E*X/sqrt(dt);
  % Columns of U0 are orthonormal, so projecting inputs leaves G*G' unchanged.
  Wr=H*Wr*H'+G*G';Wr=(Wr+Wr')/2;Htot=H*Htot;
  gain(j)=sqrt(max(0,max(eig(Wr))));prefix(j)=norm(Htot,2);
  if rankA==r
   valGain(j)=sqrt(max(0,max(eig(Rv*Wr*Rv'))));
   valPrefix(j)=norm(Rv*Htot/Rv,2);
  end
 end
 if rankA==r,Gv=-Qv'*B/Rv;mu=max(eig((Gv+Gv')/2));else,mu=NaN;end
elseif strcmp(mode,'global')
 % Square-root local elimination of bubbles, then endpoint-chain QR.
 steps=cell(1,J-1);records=cell(1,J);prev=[];prhs=[];
 for j=1:J
  dt=mesh(j+1)-mesh(j);key=sprintf('%.15g',dt);
  if isKey(cache,key),S=cache(key);else
   H=T(:,2:end)-q*endpt(2:end)';Hd=D(:,2:end)-endpt(2:end)';
   wq=sqrt(dt*w);
   mat=@(s,d)kron(wq.*d/dt,A)+kron(wq.*s,B);
   bubble=mat(H,Hd);left=mat(1-q,-ones(nq,1));right=mat(q,ones(nq,1));
   sc=sqrt(sum(bubble.^2,1));assert(all(sc>0));
   [U0,R0]=qr([bubble./sc,left,right],0);
   m=size(bubble,2);S={U0,R0,m,sc};cache(key)=S;
  end
  U0=S{1};R0=S{2};m=S{3};sc=S{4};
  b=Fproj(:,(j-1)*nq+(1:nq)).*sqrt(dt*w)';
  c=U0'*b(:);left=R0(m+1:end,m+(1:r));right=R0(m+1:end,m+r+(1:r));
  records{j}={R0,m,sc,c};f=c(m+1:end);
  if j==1
   [u,prev]=qr(right,0);prhs=u'*f;
  else
   [u,tri]=qr([prev zeros(r);left right],0);z=u'*[prhs;f];
   steps{j-1}={tri(1:r,1:r),tri(1:r,r+1:end),z(1:r)};
   prev=tri(r+1:end,r+1:end);prhs=z(r+1:end);
  end
 end
 trace(:,J+1)=prev\prhs;
 for j=J:-1:2
  a=steps{j-1};trace(:,j)=a{1}\(a{3}-a{2}*trace(:,j+1));
 end
 for j=1:J
  a=records{j};R0=a{1};m=a{2};sc=a{3};c=a{4};
  if m>0
   b=(R0(1:m,1:m)\(c(1:m)-R0(1:m,m+1:end)*[trace(:,j);trace(:,j+1)]))./sc';
   coeff(:,2:end,j)=reshape(b,r,p-1);
  end
  coeff(:,1,j)=(trace(:,j+1)-trace(:,j)-coeff(:,2:end,j)*endpt(2:end))/endpt(1);
 end
 mu=NaN;
else,error('Unknown recovery');
end
sol=struct('mesh',mesh,'degree',p,'rank',r,'trace',trace,'coeff',coeff,'mode',mode,...
 'gain',gain,'prefixGain',prefix,'valueGain',valGain,'valuePrefixGain',valPrefix,'logarithmicNorm',mu);
tt=reshape((mesh(1:end-1)+q.*diff(mesh)),1,[]);[z,dz]=brace.trajectory(sol,tt);
R=V*dz+L*z-F;weights=reshape(w*diff(mesh),1,[]);
sol.objective=sqrt(sum(mean(R.^2,1).*weights));
sol.continuity=0;
for j=1:J,sol.continuity=max(sol.continuity,norm(trace(:,j)+coeff(:,:,j)*endpt-trace(:,j+1),inf));end
end
