% Reusable normalized pricing surface and an exact comparison.
% Run from the package root after addpath(pwd).
r=run_example('F1',1,'paper');f=r.fit;P=f.model;
s=linspace(.6,1.5,81)';t=linspace(0,1,51);
z=brace.predict(f,log(s),t);ref=brace.reference(P,log(s),t);
figure; tiledlayout(1,2);nexttile;surf(t,s,z,'EdgeColor','none');
xlabel('Time to maturity');ylabel('Normalized spot');zlabel('Normalized price');title('BRACE-Finance');view(43,30);
nexttile;surf(t,s,z-ref,'EdgeColor','none');xlabel('Time to maturity');ylabel('Normalized spot');zlabel('Price error');title('Signed error');
