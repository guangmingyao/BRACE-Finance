function t=mesh(J,T)
assert(mod(J,15)==0&&J>=15);
base=T*[0,2.^(-14:0)];m=J/15;t=zeros(1,J+1);j=1;
for k=1:15
 v=linspace(base(k),base(k+1),m+1);t(j:j+m-1)=v(1:m);j=j+m;
end
t(end)=T;
end
