function As2_pred = predictMLP_2Out(X, SHEET, mlpDir)
%PREDICTMLP_2OUT  Real-scale prediction of TB and LR areas with a pretrained 2-output MLP.
%
%   As2_pred = predictMLP_2Out(X, SHEET)
%   As2_pred = predictMLP_2Out(X, SHEET, mlpDir)
%
%   Returns N x 2 real-scale areas [TB, LR].

if nargin < 3 || isempty(mlpDir), mlpDir = 'MLP_2Out'; end

paramFile = fullfile(mlpDir, ['MLP_2Out_' SHEET '.mat']);
if ~exist(paramFile, 'file')
    error('Missing MLP_2Out file for %s in %s.', SHEET, mlpDir);
end

loaded = load(paramFile);
parameters = loaded.parameters;

Cc = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5); Mx = X(:,8); My = X(:,9);
Pnorm = abs(Pu)./(b.*h.*fcu);
Mxh = Mx./(b.*h.^2.*fcu);
Myb = My./(h.*b.^2.*fcu);
features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

scl = (500./fcu)./(b.*h);

Xdl = dlarray(features);
Y = modelMLP(parameters, Xdl);
As2_pred = extractdata(Y) ./ scl;
end

function Y = modelMLP(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Y  = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end
