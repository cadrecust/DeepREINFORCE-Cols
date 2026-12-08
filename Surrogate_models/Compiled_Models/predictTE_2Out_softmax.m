function As2_pred = predictTE_2Out_softmax(X, SHEET, teDir, teDirTotal)
%PREDICTTE_2OUT_SOFTMAX  Real-scale TB / LR areas from the two-stage softmax TE.
%
%   As2_pred = predictTE_2Out_softmax(X, SHEET)
%   As2_pred = predictTE_2Out_softmax(X, SHEET, teDir, teDirTotal)
%
%   Stage 1 : pretrained total TE, loaded via predictTE (folder teDirTotal).
%   Stage 2 : TE_2Out_Softmax_<SHEET>.mat  (folder teDir), predicts
%             sharing fractions [fracTB, fracLR] which sum to 1.
%   Absolute areas are recovered as  TotalStage1 .* fractions.
%
%   X : N x 9 raw features [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%
%   Returns N x 2 real-scale areas [TB, LR] in mm^2.

if nargin < 3 || isempty(teDir),      teDir      = 'TE_2Out'; end
if nargin < 4 || isempty(teDirTotal), teDirTotal = 'TE';       end

% ---- Load Stage-2 (softmax) TE ----
paramFile = fullfile(teDir, ['TE_2Out_Softmax_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing TE_2Out_Softmax file for %s in %s.', SHEET, teDir);
end
loaded = load(paramFile);

% ---- Stage 1: total area ----
AsTot = predictTE(X, SHEET, teDirTotal);          % N x 1, mm^2
AsTot(AsTot <= 0) = eps;                          % safety guard

% ---- Stage 2: sharing fractions (same features as TE_2Out) ----
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5);
Mx = X(:,8); My = X(:,9);
features = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
            Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];

fracTB = predict(loaded.mdlTB, features);
fracLR = predict(loaded.mdlLR, features);

% Renormalize so the two fractions sum to one (trees are independent)
fracSum = fracTB + fracLR;
fracSum(fracSum <= 0) = eps;
fracTB  = fracTB ./ fracSum;
fracLR  = fracLR ./ fracSum;

% ---- Reconstruct absolute areas ----
As2_pred = [AsTot .* fracTB, AsTot .* fracLR];
end