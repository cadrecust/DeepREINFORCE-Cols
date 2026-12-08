function As_pred = predictGCN(X, SHEET, gcnDir)
%PREDICTGCN  Real-scale prediction with a single pretrained GCN.
%
%   As_pred = predictGCN(X, SHEET)
%   As_pred = predictGCN(X, SHEET, gcnDir)
%
%   X      : N x 9 real-scale features [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%   SHEET  : sheet name used at training
%   gcnDir : folder with the .mat files (default 'GCN')
%
%   Returns (N*3) x 1 real-scale areas.

if nargin < 3 || isempty(gcnDir), gcnDir = 'GCN'; end

paramFile   = fullfile(gcnDir, ['GCN_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(gcnDir, ['scalers_GCN_As_3DSym_' SHEET '.mat']);

if ~exist(paramFile,'file') || ~exist(scalersFile,'file')
    error('Missing GCN files for %s in %s.', SHEET, gcnDir);
end

loadedModel   = load(paramFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
muX = loadedScalers.muX; sigsqX = loadedScalers.sigsqX;
muY1 = loadedScalers.muY1; sigsqY1 = loadedScalers.sigsqY1;
muY2 = loadedScalers.muY2; sigsqY2 = loadedScalers.sigsqY2;
muY3 = loadedScalers.muY3; sigsqY3 = loadedScalers.sigsqY3;

[features1, features2, features3, adjacency] = buildFeatures(X);
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, adjacency, 3, muX, sigsqX);

n = size(X, 1);
nbatches = 10;
ngraphsBatch = fix(n / nbatches);
nnodesBatch  = ngraphsBatch * 3;
As = dlarray([]);
for i = 1:nbatches
    i1 = (i-1)*nnodesBatch + 1;
    if i == nbatches
        ngraphsFinal = n - (i-1)*ngraphsBatch;
        A = sparse([]);
        for j = 1:ngraphsFinal, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:end, :);
    else
        i2 = i*nnodesBatch;
        A = sparse([]);
        for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:i2, :);
    end
    Abatch = modelGCN(parameters, ds, A);
    As = cat(1, As, Abatch);
end
As = extractdata(As);

for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i1)   = As(i1)   * sqrt(sigsqY1) + muY1;
    As(i1+1) = As(i1+1) * sqrt(sigsqY2) + muY2;
    As(i1+2) = As(i1+2) * sqrt(sigsqY3) + muY3;
end
As_pred = As;
end

function Y = modelGCN(parameters, X, A)
ANorm = normalizeAdjacency(A);
Z1 = relu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
Z2 = relu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
Z3 = elu(single(full(ANorm)) * Z2 * double(parameters.mult1.Weights));
Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Y  = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

function ANorm = normalizeAdjacency(A)
A = A + speye(size(A));
degree = sum(A, 2);
degreeInvSqrt = sparse(sqrt(1./degree));
ANorm = diag(degreeInvSqrt) * A * diag(degreeInvSqrt);
end

function [features1, features2, features3, adjacency] = buildFeatures(X)
Ccx = 50; Ccy = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); poc = X(:,4); Pu = X(:,5);
ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx);
MxbMyh = 0.5*(Mxh+Myb);
features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
features2 = [Mxh,    fcu, poc, Pu, ex,  Mx];
features3 = [Myb,    fcu, poc, Pu, ey,  My];
adjacency = ones(3);
end

function [ATest, XTest] = dataPlainGNN_pred(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX)
numObservations = size(features1, 1);
numFeatures = size(features1, 2);
adjacency = repmat(adjacency, [1 1 numObservations]);
DataX = zeros(numNodesGNN, numFeatures, numObservations);
for i = 1:numObservations
    DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
end
[ATest, XTest] = preprocessPredictors(adjacency, DataX);
XTest = dlarray((XTest - muX) ./ sqrt(sigsqX));
end

function [adjacency, features] = preprocessPredictors(adjacencyData, XData)
adjacency = sparse([]); features = [];
numNodes = size(XData, 1); numFeatures = size(XData, 2);
for i = 1:size(adjacencyData, 3)
    A = adjacencyData(1:numNodes, 1:numNodes, i);
    X = XData(1:numNodes, 1:numFeatures, i);
    adjacency = blkdiag(adjacency, A);
    features = [features; X];
end
end

function y = elu(x)
y = max(0, x) + (exp(min(0, x)) - 1);
end
