function h=payoff(P,x)
assert(size(x,2)==P.d,'x must be N-by-d log spots');
switch P.id
case {'F1','F2'},g=exp(x*P.w')-P.K;
case {'F3','F4'},g=exp(x)*P.w'-P.K;
case 'F5',g=max(exp(x),[],2)-P.K;
end
h=max(g,0);
end
