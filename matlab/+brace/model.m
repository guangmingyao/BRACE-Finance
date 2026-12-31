function P=model(id,d,varargin)
% Public manuscript identifiers; parameters in normalized price coordinates.
id=upper(char(id)); assert(any(strcmp(id,{'F1','F2','F3','F4','F5'})),'Unknown contract');
assert(isscalar(d)&&d==fix(d)&&d>=1&&(strcmp(id,'F1')==(d==1)),'Invalid dimension');
assert(~strcmp(id,'F4')||mod(d,2)==0,'F4 needs an even dimension');
p=inputParser; addParameter(p,'Strike',[]);addParameter(p,'VolatilityMultiplier',1);addParameter(p,'Correlation',.35);parse(p,varargin{:});o=p.Results;
assert(o.Correlation>=0&&o.Correlation<1&&o.VolatilityMultiplier>0);
i=0:d-1;P.id=id;P.d=d;P.r=.03;P.T=1;P.K0=100;
P.vol=(.18+.02*mod(i,8))*o.VolatilityMultiplier;P.q=.005*mod(i,5);P.rho=o.Correlation;
P.a=sqrt(P.rho)*P.vol;P.v=(1-P.rho)*P.vol.^2;P.C=diag(P.v)+P.a'*P.a;
P.b=P.r-P.q-.5*P.vol.^2;P.Sigma=.04*(eye(d)+ones(d));P.w=ones(1,d)/d;
if strcmp(id,'F4'),P.w=[2*ones(1,d/2),-2*ones(1,d/2)]/d;end
K=[1 1 1 .1 1.35];P.K=K(str2double(id(2)));if ~isempty(o.Strike),P.K=o.Strike;end
assert(P.K>0);
if d<=8,P.assets=1:d;else,P.assets=[1 floor(d/2) floor(d/2)+1 d];end
end
