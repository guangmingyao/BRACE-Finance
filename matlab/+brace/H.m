function J=H(m,s)
% Expected positive part of a Gaussian with mean m, standard deviation s.
if ~isa(s,'brace.Jet'),s=m.constant(s);end
z=m.v./s.v;[F,f]=brace.normal(z);
gdiff=m.g-z.*s.g;
J=brace.Jet(m.v.*F+s.v.*f,F.*m.g+f.*s.g,...
 F.*m.a+f.*s.a+.5*f./s.v.*brace.cross(m.P,gdiff,gdiff),m.P,m.ix,...
 F.*m.h+f.*s.h+f./s.v.*gdiff(:,m.ix).^2);
end
