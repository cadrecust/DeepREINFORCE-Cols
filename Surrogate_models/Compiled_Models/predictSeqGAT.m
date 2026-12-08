function As_pred = predictSeqGAT(X, SHEET, seqDir, gatDir)
%PREDICTSEQGAT  Real-scale prediction with a single pretrained SeqGAT.
%
%   As_pred = predictSeqGAT(X, SHEET)
%   As_pred = predictSeqGAT(X, SHEET, seqDir, gatDir)
%
%   Loads SeqGAT from seqDir (default 'SeqGAT') and the pretrained GAT
%   from gatDir (default 'GAT'). SeqGAT outputs fractions that are
%   multiplied by the GAT total As.

if nargin < 3 || isempty(seqDir), seqDir = 'SeqGAT'; end
if nargin < 4 || isempty(gatDir), gatDir = 'GAT'; end

paramFile   = fullfile(seqDir, ['SeqGAT_As_3DSym_' SHEET '.mat']);
headsFile   = fullfile(seqDir, ['nHeads_SeqGAT_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(seqDir, ['scalers_SeqGAT_As_3DSym_' SHEET '.mat']);
if ~exist(paramFile,'file') || ~exist(headsFile,'file') || ~exist(scalersFile,'file')
    error('Missing SeqGAT files for %s in %s.', SHEET, seqDir);
end
loadedModel   = load(paramFile);
loadedHeads   = load(headsFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
numHeads   = loadedHeads.numHeads;
muX = loadedScalers.muX; sigsqX = loadedScalers.sigsqX;

As_GAT = predictGAT_helper(X, SHEET, gatDir);
n = size(X, 1);
totalAs_GAT = zeros(n, 1);
for i = 1:n
    i1 = (i-1)*3 + 1;
    totalAs_GAT(i) = sum(As_GAT(i1:i1+2));
end

[features1, features2, features3, adjacency] = buildFeatures(X);
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, adjacency, 3, muX, sigsqX);

nbatches = 10;
ngraphsBatch = fix(n / nbatches);
nnodesBatch  = ngraphsBatch * 3;
Yfrac = dlarray([]);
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
    Ybatch = model1FC1GAT1FC(parameters, ds, A, numHeads, false);
    Yfrac = cat(1, Yfrac, Ybatch);
end
Yfrac = extractdata(Yfrac);

As_pred = zeros(size(Yfrac));
for i = 1:n
    i1 = (i-1)*3 + 1;
    As_pred(i1:i1+2) = Yfrac(i1:i1+2) * totalAs_GAT(i);
end
end

function Y = model1FC1GAT1FC(parameters, X, A, numHeads, training)
Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
Z1 = dropout(Z1, 0.1, training);
[Z2, ~] = graphAttention(Z1, A, parameters.attn1.Weights, numHeads.attn1, "cat");
Z2 = elu(Z2) + Z1;
Z3 = elu(Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Z3 = dropout(Z3, 0.1, training);
Z5 = elu(Z3 * parameters.Decoder2.Weights + parameters.Decoder2.b);
Y = decompSoftmax(Z5);
end

function Y = decompSoftmax(x)
Xr = reshape(x, 3, []);
Y = softmax(Xr, DataFormat="CB");
Y = reshape(Y, [], 1);
end

function Z = dropout(X, Probability, training)
if training
    mask = (rand(size(X), 'like', X) > Probability);
    Z = X .* (1/(1-Probability)) .* mask;
else
    Z = X;
end
end

function As_GAT = predictGAT_helper(X, SHEET, gatDir)
paramFile   = fullfile(gatDir, ['GAT_As_3DSym_' SHEET '.mat']);
headsFile   = fullfile(gatDir, ['nHeads_GAT_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(gatDir, ['scalers_GAT_As_3DSym_' SHEET '.mat']);
if ~exist(paramFile,'file'), error('Missing pretrained GAT for %s.', SHEET); end
loadedModel = load(paramFile); loadedHeads = load(headsFile); loadedScalers = load(scalersFile);
parameters = loadedModel.parameters; numHeads = loadedHeads.numHeads;
muX = loadedScalers.muX; sigsqX = loadedScalers.sigsqX;
muY1 = loadedScalers.muY1; sigsqY1 = loadedScalers.sigsqY1;
muY2 = loadedScalers.muY2; sigsqY2 = loadedScalers.sigsqY2;
muY3 = loadedScalers.muY3; sigsqY3 = loadedScalers.sigsqY3;
[features1, features2, features3, adjacency] = buildFeatures(X);
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, adjacency, 3, muX, sigsqX);
n = size(X, 1); nbatches = 10; ngraphsBatch = fix(n/nbatches); nnodesBatch = ngraphsBatch*3;
As = dlarray([]);
for i = 1:nbatches
    i1 = (i-1)*nnodesBatch + 1;
    if i == nbatches
        ngraphsFinal = n - (i-1)*ngraphsBatch; A = sparse([]);
        for j = 1:ngraphsFinal, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:end, :);
    else
        i2 = i*nnodesBatch; A = sparse([]);
        for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:i2, :);
    end
    As = cat(1, As, modelGAT(parameters, ds, A, numHeads));
end
As = extractdata(As);
for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i1) = As(i1)*sqrt(sigsqY1)+muY1;
    As(i1+1) = As(i1+1)*sqrt(sigsqY2)+muY2;
    As(i1+2) = As(i1+2)*sqrt(sigsqY3)+muY3;
end
As_GAT = As;
end

function Y = modelGAT(parameters, X, A, numHeads)
Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
Z2 = elu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
[Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
Z3 = relu(Z3);
Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Y = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

function [features1, features2, features3, adjacency] = buildFeatures(X)
Ccx = 50; Ccy = 50;
b = X(:,1); h = X(:,2); fcu = X(:,3); poc = X(:,4); Pu = X(:,5);
ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx); MxbMyh = 0.5*(Mxh+Myb);
features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
features2 = [Mxh, fcu, poc, Pu, ex, Mx];
features3 = [Myb, fcu, poc, Pu, ey, My];
adjacency = ones(3);
end

function [ATest, XTest] = dataPlainGNN_pred(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX)
numObservations = size(features1, 1); numFeatures = size(features1, 2);
adjacency = repmat(adjacency, [1 1 numObservations]);
DataX = zeros(numNodesGNN, numFeatures, numObservations);
for i = 1:numObservations, DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)]; end
[ATest, XTest] = preprocessPredictors(adjacency, DataX);
XTest = dlarray((XTest - muX) ./ sqrt(sigsqX));
end

function [adjacency, features] = preprocessPredictors(adjacencyData, XData)
adjacency = sparse([]); features = [];
numNodes = size(XData, 1); numFeatures = size(XData, 2);
for i = 1:size(adjacencyData, 3)
    A = adjacencyData(1:numNodes, 1:numNodes, i);
    X = XData(1:numNodes, 1:numFeatures, i);
    adjacency = blkdiag(adjacency, A); features = [features; X];
end
end

function [outputFeatures, ~] = graphAttention(inputFeatures, adjacency, weights, numHeads, aggregation)
sz = size(weights.linearWeights); nOutPerHead = sz(2)/numHeads;
linearWeights = reshape(weights.linearWeights, [sz(1), nOutPerHead, numHeads]);
attentionWeights = reshape(weights.attentionWeights, [nOutPerHead, 2, numHeads]);
value = pagemtimes(inputFeatures, linearWeights);
query = pagemtimes(value, attentionWeights(:,1,:));
key = pagemtimes(value, attentionWeights(:,2,:));
attnCoeff = leakyrelu(query + permute(key,[2 1 3]), 0.2);
attnCoeff = attnCoeff + (-10e9 * (1 - adjacency));
normAttn = softmax(attnCoeff, DataFormat="BCU");
headOut = pagemtimes(normAttn, value);
if strcmp(aggregation,"cat"), outputFeatures = headOut(:,:); else, outputFeatures = mean(headOut,3); end
end

function y = elu(x)
y = max(0, x) + (exp(min(0, x)) - 1);
end
