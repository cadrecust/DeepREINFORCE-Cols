function As_pred = predictMLP(X, SHEET, mlpDir)
%PREDICTMLP  Real-scale prediction of total reinforcement area with a pretrained MLP.
%
%   As_pred = predictMLP(X, SHEET)
%   As_pred = predictMLP(X, SHEET, mlpDir)
%
%   X      : N x 9 real-scale features [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%   SHEET  : sheet name used at training (e.g. 'N_3000')
%   mlpDir : folder containing the .mat file (default 'MLP')
%
%   Returns N x 1 real-scale total areas.

if nargin < 3 || isempty(mlpDir), mlpDir = 'MLP'; end

paramFile = fullfile(mlpDir, ['MLP_As_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing MLP file for %s in %s.', SHEET, mlpDir);
end

loaded = load(paramFile);
parameters = loaded.parameters;

% Build features and scaling factor from raw X
Cc = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5); Mx = X(:,8); My = X(:,9);
Pnorm = abs(Pu)./(b.*h.*fcu);
Mxh = Mx./(b.*h.^2.*fcu);
Myb = My./(h.*b.^2.*fcu);
features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

scl = (500./fcu)./(b.*h);

Xdl = dlarray(features);
Y = modelMLP(parameters, Xdl);
As_pred = extractdata(Y) ./ scl;
end

function Y = modelMLP(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Y  = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end
