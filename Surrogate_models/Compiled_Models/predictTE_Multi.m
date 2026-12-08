function As2_pred = predictTE_Multi(X, SHEET, teDir)
%PREDICTTE_TB_LR  Real-scale prediction of TB and LR areas using two separate pretrained Tree Ensembles.
%
%   As2_pred = predictTE_TB_LR(X, SHEET)
%   As2_pred = predictTE_TB_LR(X, SHEET, teDir)
%
%   Returns N x 2 real-scale areas [TB, LR].

if nargin < 3 || isempty(teDir), teDir = 'TE_Multi'; end

fileTB = fullfile(teDir, ['TE_TB_' SHEET '.mat']);
fileLR = fullfile(teDir, ['TE_LR_' SHEET '.mat']);
if ~exist(fileTB,'file') || ~exist(fileLR,'file')
    error('Missing TE_TB or TE_LR file for %s in %s.', SHEET, teDir);
end

loadedTB = load(fileTB);
loadedLR = load(fileLR);

% Build the 5 features used by the TE models
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5);
Mx = X(:,8); My = X(:,9);
features = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
            Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];

predTB = predict(loadedTB.mdlTB, features);
predLR = predict(loadedLR.mdlLR, features);
As2_pred = [predTB, predLR];
end
