function verify_paper_results()
% Verify archived Python prediction errors from MATLAB-readable arrays.
% This does not execute BRACE-Finance or certify the MATLAB solver.
root=fullfile(fileparts(mfilename('fullpath')),'benchmarks','standardized_timing');
records=readtable(fullfile(root,'records.csv'),'TextType','string');
files=dir(fullfile(root,'*_prices.mat')); count=0;
for i=1:numel(files)
    parts=split(string(files(i).name),'_');
    d=str2double(extractAfter(parts(2),1)); seed=str2double(parts(3));
    rows=records(records.benchmark==parts(1)&records.dimension==d&records.seed==seed,:);
    a=load(fullfile(root,files(i).name)); names=string(a.method_names);
    den=sqrt(mean(a.Y(:).^2)); unc=sqrt(mean(a.U(:).^2))/den;
    assert(numel(names)==height(rows));
    for j=1:numel(names)
        r=rows(rows.method==names(j),:); assert(height(r)==1);
        e=a.predictions(:,:,j)-a.Y;
        discrepancy=sqrt(mean(e(:).^2))/den;
        assert(abs(discrepancy-r.relative_rms)<=1e-12+1e-9*abs(r.relative_rms));
        assert(abs(unc-r.reference_uncertainty)<=1e-12+1e-9*abs(r.reference_uncertainty));
        count=count+1;
    end
end
assert(numel(files)==30 && count==150);
fprintf('Verified %d original Python method/seed records in %d paired workloads.\n',count,numel(files));
end
