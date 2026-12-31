function data=read_paper_results(benchmark,filename)
% Read the original Python manuscript results, not native MATLAB simulations.
root=fileparts(mfilename('fullpath'));
id=char(benchmark);
names={'F1_single_asset_call','F2_geometric_basket','F3_arithmetic_basket','F4_signed_spread','F5_maximum_call'};
j=find(strcmp(id,cellfun(@(x)x(1:2),names,'UniformOutput',false)),1);
assert(~isempty(j),'Unknown public benchmark identifier');
 folder=fullfile(root,'benchmarks','python_archive',names{j});
if nargin<2
    files=dir(fullfile(folder,'*.csv'));
    data={files.name}';
    return
end
filename=char(filename);
assert(endsWith(filename,'.csv') && strcmp(filename,erase(filename,{'/','\'})), 'Provide a CSV basename');
data=readtable(fullfile(folder,filename),'TextType','string');
end
