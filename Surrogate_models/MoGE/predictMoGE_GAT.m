function As_pred = predictMoGE_GAT(X, weights, gatDir)
%PREDICTMOGE_GAT Mixture-of-Experts prediction using three pretrained GAT models.
%
%   As_pred = predictMoGE_GAT(X, weights)
%   As_pred = predictMoGE_GAT(X, weights, gatDir)
%
%   Inputs
%   ------
%   X       : N x 9 real-scale features
%             columns = [b, h, fcu, poc, Pu, ex, ey, Mx, My]
%   weights : 1x3 or 3x1 vector of mixture weights
%             weights(1) -> expert trained on 1Db_3000
%             weights(2) -> expert trained on 2Db_3000
%             weights(3) -> expert trained on 3Db_3000
%   gatDir  : folder containing the expert models (default 'GATs')
%
%   Output
%   ------
%   As_pred : (N*3) x 1 real-scale rebar areas
%             stacked as [corners; top-bottom; left-right] per graph

if nargin < 3 || isempty(gatDir), gatDir = 'GATs'; end

% Ensure row vector
weights = weights(:)';
% Softmax (numerically stable)
w = exp(weights - max(weights));
w = w / sum(w);
sheets = {'1Db_3000', '2Db_3000', '3Db_3000'};

n = size(X, 1);
As_all = zeros(n*3, 3);   % columns = experts
for k = 1:3
    SHEET = sheets{k};
    As_all(:, k) = predictOneGAT(X, SHEET, gatDir);
end
% Weighted combination (soft routing)
As_pred = As_all * w(:);
end

%% ----------------------------------------------------------------------
function As = predictOneGAT(X, SHEET, gatDir)
% Load one expert and produce real-scale predictions
nameModel  = ['GAT_As_3DSym_' SHEET];
nameHeads  = ['nHeads_GAT_As_3DSym_' SHEET];
nameScalers = ['scalers_GAT_As_3DSym_' SHEET];
paramFile   = fullfile(gatDir, [nameModel '.mat']);
headsFile   = fullfile(gatDir, [nameHeads '.mat']);
scalersFile = fullfile(gatDir, [nameScalers '.mat']);
if ~exist(paramFile, 'file') || ~exist(headsFile, 'file') || ~exist(scalersFile, 'file')
    error('Missing GAT files for sheet %s in folder %s.', SHEET, gatDir);
end
loadedModel  = load(paramFile);
loadedHeads  = load(headsFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
numHeads   = loadedHeads.numHeads;
muX     = loadedScalers.muX;
sigsqX  = loadedScalers.sigsqX;
muY1    = loadedScalers.muY1;   sigsqY1 = loadedScalers.sigsqY1;
muY2    = loadedScalers.muY2;   sigsqY2 = loadedScalers.sigsqY2;
muY3    = loadedScalers.muY3;   sigsqY3 = loadedScalers.sigsqY3;
% Feature engineering (identical to training)
Ccx = 50; Ccy = 50;
b  = X(:,1); h  = X(:,2);
fcu = X(:,3); poc = X(:,4); Pu = X(:,5);
ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx);
MxbMyh = 0.5*(Mxh+Myb);
features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
features2 = [Mxh,    fcu, poc, Pu, ex,  Mx];
features3 = [Myb,    fcu, poc, Pu, ey,  My];
numNodesGNN = 3;
adjacency = ones(numNodesGNN);   % fully connected (same as training)
% Build graph data and normalize with this expert's input scalers
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, ...
                                adjacency, numNodesGNN, muX, sigsqX);
n = size(X, 1);
if n == 1
    A = adjacency;
    As = modelGAT(parameters, Xnorm, A, numHeads);
else
    nbatches = min(10, n);
    ngraphsBatch = floor(n / nbatches);
    nnodesBatch  = ngraphsBatch * 3;
    As = dlarray([]);
    for i = 1:nbatches
        if i < nbatches
            i1 = (i-1)*nnodesBatch + 1;
            i2 = i*nnodesBatch;
            A = sparse([]);
            for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
            ds = Xnorm(i1:i2, :);
        else
            i1 = (i-1)*nnodesBatch + 1;
            ngraphsFinal = n - (i-1)*ngraphsBatch;
            A = sparse([]);
            for j = 1:ngraphsFinal, A = blkdiag(A, adjacency); end
            ds = Xnorm(i1:end, :);
        end
        AsBatch = modelGAT(parameters, ds, A, numHeads);
        As = cat(1, As, AsBatch);
    end
end
As = extractdata(As);
% Denormalize with this expert's output scalers
for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i1,1)   = As(i1,1)   * sqrt(sigsqY1) + muY1;
    As(i1+1,1) = As(i1+1,1) * sqrt(sigsqY2) + muY2;
    As(i1+2,1) = As(i1+2,1) * sqrt(sigsqY3) + muY3;
end
end

%% ----------------------------------------------------------------------
function Y = modelGAT(parameters, X, A, numHeads)
% Forward pass of the pretrained GAT
Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
Z2 = elu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
[Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
Z3 = relu(Z3);
Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Y  = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

%% ----------------------------------------------------------------------
function [ATest, XTest] = dataPlainGNN_pred(features1, features2, features3, ...
                                           adjacency, numNodesGNN, muX, sigsqX)
numObservations = size(features1, 1);
numFeatures     = size(features1, 2);
adjacency = repmat(adjacency, [1 1 numObservations]);
DataX = zeros(numNodesGNN, numFeatures, numObservations);
for i = 1:numObservations
    DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
end
[ATest, XTest] = preprocessDataAsPlainGNN(adjacency, DataX);
% Force compatible shapes
muX    = double(reshape(muX, 1, []));
sigsqX = double(reshape(sigsqX, 1, []));
XTest = dlarray((XTest - muX) ./ sqrt(sigsqX));
end

function [adjacency, features] = preprocessDataAsPlainGNN(adjacencyData, XData)
[adjacency, features] = preprocessPredictors(adjacencyData, XData);
end

function [adjacency, features] = preprocessPredictors(adjacencyData, XData)
adjacency = sparse([]);
features  = [];
numNodes    = size(XData, 1);
numFeatures = size(XData, 2);
for i = 1:size(adjacencyData, 3)
    A = adjacencyData(1:numNodes, 1:numNodes, i);
    X = XData(1:numNodes, 1:numFeatures, i);
    adjacency = blkdiag(adjacency, A);
    features  = [features; X];
end
end

%% ----------------------------------------------------------------------
function [outputFeatures, normAttentionCoeff] = graphAttention(inputFeatures, adjacency, weights, numHeads, aggregation)
szFeatureMaps = size(weights.linearWeights);
numOutputFeatureMapsPerHead = szFeatureMaps(2)/numHeads;
linearWeights    = reshape(weights.linearWeights, [szFeatureMaps(1), numOutputFeatureMapsPerHead, numHeads]);
attentionWeights = reshape(weights.attentionWeights, [numOutputFeatureMapsPerHead, 2, numHeads]);
value = pagemtimes(inputFeatures, linearWeights);
query = pagemtimes(value, attentionWeights(:,1,:));
key   = pagemtimes(value, attentionWeights(:,2,:));
attentionCoefficients = leakyrelu(query + permute(key, [2 1 3]), 0.2);
attentionCoefficients = attentionCoefficients + (-10e9 * (1 - adjacency));
normAttentionCoeff    = softmax(attentionCoefficients, DataFormat="BCU");
headOutputFeatures    = pagemtimes(normAttentionCoeff, value);
if strcmp(aggregation, "cat")
    outputFeatures = headOutputFeatures(:,:);
else
    outputFeatures = mean(headOutputFeatures, 3);
end
end

function y = elu(x)
y = max(0, x) + (exp(min(0, x)) - 1);
end
