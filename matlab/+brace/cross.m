function q=cross(P,g,h)
% Row-wise carré du champ for diagonal-plus-one-factor covariance.
q=sum(g.*h.*P.v,2)+(g*P.a').*(h*P.a');
end
