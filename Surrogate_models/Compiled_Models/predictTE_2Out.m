function As2_pred = predictTE_2Out(X, SHEET, teDir)
%PREDICTTE_2OUT  Real-scale prediction of TB and LR areas with a pretrained multi Tree Ensemble.
%
%   As2_pred = predictTE_2Out(X, SHEET)
%   As2_pred = predictTE_2Out(X, SHEET, teDir)
%
%   Returns N x 2 real-scale areas [TB, LR].

if nargin < 3 || isempty(teDir), teDir = 'TE_2Out'; end

paramFile = fullfile(teDir, ['TE_2Out_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing TE_2Out file for %s in %s.', SHEET, teDir);
end

loaded = load(paramFile);

% Build the 5 features used by the TE models
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5);
Mx = X(:,8); My = X(:,9);
features = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
            Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];

predTB = predict(loaded.mdlTB, features);
predLR = predict(loaded.mdlLR, features);
As2_pred = [predTB, predLR];
end
