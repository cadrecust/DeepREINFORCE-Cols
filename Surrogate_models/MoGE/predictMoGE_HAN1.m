function As_pred = predictMoGE_HAN1(X, weights, hanDir, gatDir, xgbDir)
%PREDICTMOGE_HAN1 Mixture-of-Experts prediction using three pretrained HAN1 models.
%
%   As_pred = predictMoGE_HAN1(X, weights)
%   As_pred = predictMoGE_HAN1(X, weights, hanDir, gatDir, xgbDir)
%
%   Each expert loads HAN1 + GAT (for As) + XGBoost (for class).
%   Works for any number of samples, including a single row.

if nargin < 3 || isempty(hanDir), hanDir = 'HAN1s'; end
if nargin < 4 || isempty(gatDir), gatDir = 'GATs'; end
if nargin < 5 || isempty(xgbDir), xgbDir = 'XGBoosts'; end

weights = weights(:)';
w = exp(weights - max(weights));
w = w / sum(w);

sheets = {'1Db_3000', '2Db_3000', '3Db_3000'};

n = size(X, 1);
As_all = zeros(n*3, 3);

for k = 1:3
    As_all(:, k) = predictOneHAN1(X, sheets{k}, hanDir, gatDir, xgbDir);
end

As_pred = As_all * w(:);
end

%% ----------------------------------------------------------------------
function As = predictOneHAN1(X, SHEET, hanDir, gatDir, xgbDir)
paramFile   = fullfile(hanDir, ['HAN_As_3DSym_' SHEET '.mat']);
headsFile   = fullfile(hanDir, ['nHeads_HAN_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(hanDir, ['scalers_HAN_As_3DSym_' SHEET '.mat']);
if ~exist(paramFile,'file') || ~exist(headsFile,'file') || ~exist(scalersFile,'file')
    error('Missing HAN1 files for %s in %s.', SHEET, hanDir);
end
loadedModel   = load(paramFile);
loadedHeads   = load(headsFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
numHeads   = loadedHeads.numHeads;

muX = loadedScalers.muX;
sigsqX = loadedScalers.sigsqX;
muY = loadedScalers.muY(:);
sigsqY = loadedScalers.sigsqY(:);

As_GAT = predictGAT_As(X, SHEET, gatDir);
classRDP = predictClassXGBoost(X, As_GAT, SHEET, xgbDir);

[features1, features2, features3, adjacency] = buildFeaturesHAN(X);
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, adjacency, 3, muX, sigsqX);

n = size(X, 1);
if n == 1
    A = adjacency;
    Ynorm = modelHAN(parameters, Xnorm, A, numHeads, false, classRDP);
else
    nbatches = min(10, n);
    ngraphsBatch = floor(n / nbatches);
    nnodesBatch  = ngraphsBatch * 3;
    Ynorm = dlarray([]);
    for i = 1:nbatches
        if i < nbatches
            i1 = (i-1)*nnodesBatch + 1;
            i2 = i*nnodesBatch;
            g1 = (i-1)*ngraphsBatch + 1;
            g2 = i*ngraphsBatch;
            A = sparse([]);
            for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
            ds = Xnorm(i1:i2, :);
            cBatch = classRDP(g1:g2);
        else
            i1 = (i-1)*nnodesBatch + 1;
            g1 = (i-1)*ngraphsBatch + 1;
            ngraphsFinal = n - (i-1)*ngraphsBatch;
            A = sparse([]);
            for j = 1:ngraphsFinal, A = blkdiag(A, adjacency); end
            ds = Xnorm(i1:end, :);
            cBatch = classRDP(g1:end);
        end
        Ybatch = modelHAN(parameters, ds, A, numHeads, false, cBatch);
        Ynorm = cat(1, Ynorm, Ybatch);
    end
end
Ynorm = extractdata(Ynorm);

As = zeros(size(Ynorm));
for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i1:i1+2) = Ynorm(i1:i1+2) .* sqrt(sigsqY) + muY;
end
end

%% ----------------------------------------------------------------------
function classRDP = predictClassXGBoost(X, As_GAT, SHEET, xgbDir)
modelPath = fullfile(xgbDir, ['xgboost_model_' SHEET '_As.json']);
scalerPath = fullfile(xgbDir, ['scaler_' SHEET '_As.pkl']);
if ~exist(modelPath,'file') || ~exist(scalerPath,'file')
    error('Missing XGBoost model/scaler for %s in %s.', SHEET, xgbDir);
end
scalerXG = py.joblib.load(scalerPath);
muX_XG = double(scalerXG.mean_.tolist());
try
    sigsqX_XG = double(scalerXG.var_.tolist());
catch
    sigsqX_XG = double(scalerXG.scale_.tolist()).^2;
end

n = size(X, 1);
b = X(:,1); h = X(:,2); fcu1 = X(:,3); pu1 = X(:,5);
ex1 = X(:,6); ey1 = X(:,7); mux1 = X(:,8); muy1 = X(:,9);
bhratio = b./h; b60 = 60./b; h60 = 60./h;
punorm = pu1 ./ (b .* h .* fcu1);
mux_norm = mux1 ./ (b.* h.^2 .* fcu1);
muy_norm = muy1 ./ (h.* b.^2 .* fcu1);
ex1_h = ex1./h; ey1_b = ey1./b;

As = zeros(n, 1);
for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i) = sum(As_GAT(i1:i1+2));
end
features = [b, h, ex1, ey1, As, bhratio, b60, h60, punorm, mux_norm, muy_norm, ex1_h, ey1_b];
features = (features - muX_XG) ./ sqrt(sigsqX_XG);
classRDP = predict_xgboost_python(modelPath, features)';
end

function classRDP = predict_xgboost_python(modelPath, features)
    py.importlib.import_module('xgboost');
    py.importlib.import_module('numpy');
    features = double(features);
    % Force 2-D (n_samples x 13) even for a single row
    pyFeatures = py.numpy.array(features, pyargs('ndmin', int32(2), 'dtype', 'float64'));
    xgb_model = py.xgboost.XGBClassifier();
    xgb_model.load_model(modelPath);
    pyPred = xgb_model.predict(pyFeatures);
    classRDP = double(pyPred.tolist()) + 1;
end

%% ----------------------------------------------------------------------
function Y = modelHAN(parameters, X, A, numHeads, training, classRDP)
N = size(X, 1); nGraphs = N / 3;
Z21 = zeros(N, size(parameters.Embedding1.Weights, 2), "like", X);
Z22 = zeros(size(Z21), "like", X); Z23 = zeros(size(Z21), "like", X);
for g = 1:nGraphs
    idx = (g-1)*3 + (1:3); c = classRDP(g);
    Xg = X(idx, :); Ag = A(idx, idx);
    if c == 1
        Z1 = elu(Xg * parameters.Embedding1.Weights + parameters.Embedding1.b);
        [Zg, ~] = graphAttention(Z1, Ag, parameters.attn1.Weights, numHeads.attn1, "cat");
        Z21(idx, :) = elu(Zg) + Z1;
    elseif c == 2
        Z1 = elu(Xg * parameters.Embedding2.Weights + parameters.Embedding2.b);
        [Zg, ~] = graphAttention(Z1, Ag, parameters.attn2.Weights, numHeads.attn2, "cat");
        Z22(idx, :) = elu(Zg) + Z1;
    else
        Z1 = elu(Xg * parameters.Embedding3.Weights + parameters.Embedding3.b);
        [Zg, ~] = graphAttention(Z1, Ag, parameters.attn3.Weights, numHeads.attn3, "cat");
        Z23(idx, :) = elu(Zg) + Z1;
    end
end
[Z2, ~] = semanticAttentionHAN([Z21, Z22, Z23], parameters.SemanticAttention, training);
Z2 = elu(Z2);
Z3 = elu(Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Y = elu(Z3 * parameters.Decoder2.Weights + parameters.Decoder2.b);
end

function [aggregated, weights] = semanticAttentionHAN(class_features, params, training)
N = size(class_features, 1); D = size(class_features, 2) / 3;
hidden_dim = size(params.WeightsClass{1}, 2);
class_3d = reshape(class_features, N, 3, D);
class_perm = permute(class_3d, [1, 3, 2]);
W_tensor = cat(3, params.WeightsClass{1}, params.WeightsClass{2}, params.WeightsClass{3});
transformed = pagemtimes(class_perm, W_tensor);
query = reshape(params.SemanticQuery, hidden_dim, 1, 1);
scores_3d = pagemtimes(transformed, query);
scores = reshape(scores_3d, N, 3);
weights = softmax(scores, DataFormat="BC");
if training, weights = dropout(weights, 0.1, true); end
weights_exp = reshape(weights, N, 3, 1);
aggregated = reshape(sum(class_3d .* weights_exp, 2), N, D);
end

function Z = dropout(X, Probability, training)
if training
    mask = (rand(size(X), 'like', X) > Probability);
    Z = X * (1/(1-Probability)) .* mask;
else
    Z = X;
end
end

%% ----------------------------------------------------------------------
function As_GAT = predictGAT_As(X, SHEET, gatDir)
paramFile   = fullfile(gatDir, ['GAT_As_3DSym_' SHEET '.mat']);
headsFile   = fullfile(gatDir, ['nHeads_GAT_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(gatDir, ['scalers_GAT_As_3DSym_' SHEET '.mat']);
if ~exist(paramFile,'file') || ~exist(headsFile,'file') || ~exist(scalersFile,'file')
    error('Missing pretrained GAT for %s in %s.', SHEET, gatDir);
end
loadedModel   = load(paramFile);
loadedHeads   = load(headsFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
numHeads   = loadedHeads.numHeads;
muX = loadedScalers.muX; sigsqX = loadedScalers.sigsqX;
muY1 = loadedScalers.muY1; sigsqY1 = loadedScalers.sigsqY1;
muY2 = loadedScalers.muY2; sigsqY2 = loadedScalers.sigsqY2;
muY3 = loadedScalers.muY3; sigsqY3 = loadedScalers.sigsqY3;

[features1, features2, features3, adjacency] = buildFeaturesGAT(X);
[~, Xnorm] = dataPlainGNN_pred(features1, features2, features3, adjacency, 3, muX, sigsqX);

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
        Abatch = modelGAT(parameters, ds, A, numHeads);
        As = cat(1, As, Abatch);
    end
end
As = extractdata(As);
for i = 1:n
    i1 = (i-1)*3 + 1;
    As(i1)   = As(i1)   * sqrt(sigsqY1) + muY1;
    As(i1+1) = As(i1+1) * sqrt(sigsqY2) + muY2;
    As(i1+2) = As(i1+2) * sqrt(sigsqY3) + muY3;
end
As_GAT = As;
end

function Y = modelGAT(parameters, X, A, numHeads)
Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
Z2 = elu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
[Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
Z3 = relu(Z3);
Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
Y  = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

%% ----------------------------------------------------------------------
function [features1, features2, features3, adjacency] = buildFeaturesHAN(X)
Cc = 50;
b = X(:,1); h = X(:,2);
ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
Mxh = Mx./(h-Cc); Myb = My./(b-Cc);
MxbMyh = 0.5*(Mxh+Myb);
features1 = [MxbMyh, X(:,4:5), exy, Mxy];
features2 = [Mxh,    X(:,4:5), ex,  Mx];
features3 = [Myb,    X(:,4:5), ey,  My];
adjacency = ones(3);
end

function [features1, features2, features3, adjacency] = buildFeaturesGAT(X)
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
muX    = double(reshape(muX, 1, []));
sigsqX = double(reshape(sigsqX, 1, []));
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

function [outputFeatures, attnCoeff] = graphAttention(inputFeatures, adjacency, weights, numHeads, aggregation)
sz = size(weights.linearWeights);
nOutPerHead = sz(2)/numHeads;
linearWeights = reshape(weights.linearWeights, [sz(1), nOutPerHead, numHeads]);
attentionWeights = reshape(weights.attentionWeights, [nOutPerHead, 2, numHeads]);
value = pagemtimes(inputFeatures, linearWeights);
query = pagemtimes(value, attentionWeights(:,1,:));
key   = pagemtimes(value, attentionWeights(:,2,:));
attnCoeff = leakyrelu(query + permute(key,[2 1 3]), 0.2);
attnCoeff = attnCoeff + (-10e9 * (1 - adjacency));
normAttn = softmax(attnCoeff, DataFormat="BCU");
headOut = pagemtimes(normAttn, value);
if strcmp(aggregation,"cat"), outputFeatures = headOut(:,:); else, outputFeatures = mean(headOut,3); end
end

function y = elu(x)
y = max(0, x) + (exp(min(0, x)) - 1);
end
