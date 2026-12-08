function As_pred = predictTE(X, SHEET, teDir)
%PREDICTTE  Real-scale prediction of total reinforcement area with a pretrained Tree Ensemble.
%
%   As_pred = predictTE(X, SHEET)
%   As_pred = predictTE(X, SHEET, teDir)
%
%   X      : N x 9 real-scale features [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%   SHEET  : sheet name used at training (e.g. 'N_3000')
%   teDir  : folder containing the .mat file (default 'TE')
%
%   Returns N x 1 real-scale total areas.

if nargin < 3 || isempty(teDir), teDir = 'TE'; end

paramFile = fullfile(teDir, ['TE_As_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing TE file for %s in %s.', SHEET, teDir);
end

loaded = load(paramFile);
mdl = loaded.mdl;

% Build the 5 features used by the TE models
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5);
Mx = X(:,8); My = X(:,9);
features = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
            Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];

As_pred = predict(mdl, features);
end
