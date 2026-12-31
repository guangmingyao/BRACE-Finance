function [F,f,logF]=normal(z)
% Stable normal cdf, density and log-cdf, no Statistics Toolbox needed.
F=.5*erfc(-z/sqrt(2));f=exp(-.5*z.^2)/sqrt(2*pi);
if nargout>2
 logF=log(F); k=z<-5;
 logF(k)=log(.5)+log(erfcx(-z(k)/sqrt(2)))-.5*z(k).^2;
end
end
