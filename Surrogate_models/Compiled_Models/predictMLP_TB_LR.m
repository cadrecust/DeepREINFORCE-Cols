function As2_pred = predictMLP_TB_LR(X, SHEET, mlpDir)
%PREDICTMLP_TB_LR  Real-scale prediction of TB and LR areas using two separate pretrained MLPs.
%
%   As2_pred = predictMLP_TB_LR(X, SHEET)
%   As2_pred = predictMLP_TB_LR(X, SHEET, mlpDir)
%
%   Returns N x 2 real-scale areas [TB, LR].

if nargin < 3 || isempty(mlpDir), mlpDir = 'MLP_Multi'; end

fileTB = fullfile(mlpDir, ['MLP_TB_' SHEET '.mat']);
fileLR = fullfile(mlpDir, ['MLP_LR_' SHEET '.mat']);
if ~exist(fileTB,'file') || ~exist(fileLR,'file')
    error('Missing MLP_TB or MLP_LR file for %s in %s.', SHEET, mlpDir);
end

loadedTB = load(fileTB);
loadedLR = load(fileLR);

Cc = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5); Mx = X(:,8); My = X(:,9);
Pnorm = abs(Pu)./(b.*h.*fcu);
Mxh = Mx./(b.*h.^2.*fcu);
Myb = My./(h.*b.^2.*fcu);
features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

scl = (500./fcu)./(b.*h);
Xdl = dlarray(features);

Y_TB = modelMLP(loadedTB.parameters, Xdl);
Y_LR = modelMLP(loadedLR.parameters, Xdl);

As2_pred = [extractdata(Y_TB), extractdata(Y_LR)] ./ scl;
end

function Y = modelMLP(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Y  = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end
