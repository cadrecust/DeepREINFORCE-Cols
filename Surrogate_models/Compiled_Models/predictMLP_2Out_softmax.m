function As2_pred = predictMLP_2Out_softmax(X, SHEET, mlpDir, mlpDirTotal)
%PREDICTMLP_2OUT_SOFTMAX  Real-scale TB / LR areas from the two-stage softmax MLP.
%
%   As2_pred = predictMLP_2Out_softmax(X, SHEET)
%   As2_pred = predictMLP_2Out_softmax(X, SHEET, mlpDir, mlpDirTotal)
%
%   Stage 1 : pretrained total MLP (MLP_As_<SHEET>.mat) loaded via predictMLP.
%   Stage 2 : MLP_2Out_Softmax_<SHEET>.mat, 2-output MLP with a softmax
%             decoder -> sharing fractions that sum to 1.
%   Absolute areas are recovered as  TotalStage1 .* fractions.
%
%   X : N x 9 raw features [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%
%   Returns N x 2 real-scale areas [TB, LR] in mm^2.

if nargin < 3 || isempty(mlpDir),      mlpDir      = 'MLP_2Out'; end
if nargin < 4 || isempty(mlpDirTotal), mlpDirTotal = 'MLP';      end

% ---- Load Stage-2 (softmax) MLP ----
paramFile = fullfile(mlpDir, ['MLP_2Out_Softmax_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing MLP_2Out_Softmax file for %s in %s.', SHEET, mlpDir);
end
loaded = load(paramFile);
parameters = loaded.parameters;

% ---- Stage 1: total area ----
% predictMLP must exist in your project (the counterpart of predictTE).
AsTot = predictMLP(X, SHEET, mlpDirTotal);        % N x 1, mm^2
AsTot(AsTot <= 0) = eps;

% ---- Stage 2: sharing fractions ----
% Feature engineering identical to the training script.
Cc = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5);
Mx = X(:,8); My = X(:,9);
Pnorm = abs(Pu)./(b.*h.*fcu);
Mxh   = Mx./(b.*h.^2.*fcu);
Myb   = My./(h.*b.^2.*fcu);
features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

Xdl = dlarray(features);
Y   = modelMLP_softmax(parameters, Xdl);          % N x 2, rows sum to 1
frac = extractdata(Y);

fracTB = frac(:,1);
fracLR = frac(:,2);

% Renormalize as a safety net (softmax already sums to 1)
fracSum = fracTB + fracLR;
fracSum(fracSum <= 0) = eps;
fracTB  = fracTB ./ fracSum;
fracLR  = fracLR ./ fracSum;

% ---- Reconstruct absolute areas ----
As2_pred = [AsTot .* fracTB, AsTot .* fracLR];
end

function Y = modelMLP_softmax(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Y  = softmax(Z3, DataFormat="BC");
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end