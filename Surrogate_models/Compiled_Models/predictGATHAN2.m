function As_pred = predictGATHAN2(X, SHEET, hanDir, gatDir, xgbDir)
%PREDICTGATHAN2  Real-scale prediction with pretrained GATHAN2 (soft routing).
%
%   As_pred = predictGATHAN2(X, SHEET)
%   As_pred = predictGATHAN2(X, SHEET, hanDir, gatDir, xgbDir)
%
%   Defaults: hanDir='GATHAN', gatDir='GAT', xgbDir='XGBoost_As'
%   Always computes all three branches; semantic attention receives a soft bias
%   toward the XGBoost-predicted class.

if nargin < 3 || isempty(hanDir), hanDir = 'GAT_HAN2'; end
if nargin < 4 || isempty(gatDir), gatDir = 'GAT'; end
if nargin < 5 || isempty(xgbDir), xgbDir = 'XGBoost_As'; end

paramFile   = fullfile(hanDir, ['GATHAN_As_3DSym_' SHEET '.mat']);
headsFile   = fullfile(hanDir, ['nHeads_GATHAN_As_3DSym_' SHEET '.mat']);
scalersFile = fullfile(hanDir, ['scalers_GATHAN_As_3DSym_' SHEET '.mat']);
if ~exist(paramFile,'file') || ~exist(headsFile,'file') || ~exist(scalersFile,'file')
    error('Missing GATHAN2 files for %s in %s.', SHEET, hanDir);
end
loadedModel   = load(paramFile);
loadedHeads   = load(headsFile);
loadedScalers = load(scalersFile);
parameters = loadedModel.parameters;
numHeads   = loadedHeads.numHeads;

muX_cls   = {loadedScalers.muXClass1, loadedScalers.muXClass2, loadedScalers.muXClass3};
sigsq_cls = {loadedScalers.sigXClass1, loadedScalers.sigXClass2, loadedScalers.sigXClass3};

As_GAT = predictGAT_helper(X, SHEET, gatDir);
n = size(X, 1);
totalAs_GAT = zeros(n, 1);
for i = 1:n
    i1 = (i-1)*3 + 1;
    totalAs_GAT(i) = sum(As_GAT(i1:i1+2));
end
classRDP = predictClassXGBoost(X, As_GAT, SHEET, xgbDir);

[features1, features2, features3, adjacency] = buildFeatures(X);
numNodes = 3; numFeat = size(features1, 2);
DataX = zeros(numNodes, numFeat, n);
for i = 1:n
    DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
end
adjRep = repmat(adjacency, [1 1 n]);
[~, Xraw] = preprocessPredictors(adjRep, DataX);

% Per-class feature normalization (same as training)
Xnorm = zeros(size(Xraw));
for g = 1:n
    c = classRDP(g);
    if c < 1 || c > 3, c = 3; end
    mu = muX_cls{c};
    sg = sigsq_cls{c};
    if isempty(mu), mu = 0; sg = 1; end
    idx = (g-1)*3 + (1:3);
    Xnorm(idx, :) = (Xraw(idx, :) - mu) ./ sqrt(sg);
end
Xnorm = dlarray(Xnorm);

% Batched inference (can mix classes because soft routing is class-agnostic at branch level)
nbatches = 10;
ngraphsBatch = fix(n / nbatches);
nnodesBatch  = ngraphsBatch * 3;
Yfrac = dlarray([]);
for i = 1:nbatches
    i1 = (i-1)*nnodesBatch + 1;
    g1 = (i-1)*ngraphsBatch + 1;
    if i == nbatches
        ngraphsFinal = n - (i-1)*ngraphsBatch;
        A = sparse([]);
        for j = 1:ngraphsFinal, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:end, :);
        cBatch = classRDP(g1:end);
    else
        i2 = i*nnodesBatch;
        g2 = i*ngraphsBatch;
        A = sparse([]);
        for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
        ds = Xnorm(i1:i2, :);
        cBatch = classRDP(g1:g2);
    end
    Yfrac = cat(1, Yfrac, modelHAN_soft(parameters, ds, A, numHeads, false, cBatch));
end
Yfrac = extractdata(Yfrac);

As_pred = zeros(size(Yfrac));
for i = 1:n
    i1 = (i-1)*3 + 1;
    As_pred(i1:i1+2) = Yfrac(i1:i1+2) * totalAs_GAT(i);
end
end

%% Soft-routing model (matches train_test_gathan2)
function Y = modelHAN_soft(parameters, X, A, numHeads, training, classRDP)
    Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    [Z21, ~] = graphAttention(Z1, A, parameters.attn1.Weights, numHeads.attn1, "cat");
    Z21 = elu(Z21) + Z1;

    Z1 = elu(X * parameters.Embedding2.Weights + parameters.Embedding2.b);
    [Z22, ~] = graphAttention(Z1, A, parameters.attn2.Weights, numHeads.attn2, "cat");
    Z22 = elu(Z22) + Z1;

    Z1 = elu(X * parameters.Embedding3.Weights + parameters.Embedding3.b);
    [Z23, ~] = graphAttention(Z1, A, parameters.attn3.Weights, numHeads.attn3, "cat");
    Z23 = elu(Z23) + Z1;

    [Z2, ~] = semanticAttentionHAN_soft([Z21, Z22, Z23], parameters.SemanticAttention, classRDP);
    Z2 = elu(Z2);
    Z3 = elu(Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b);
    Z5 = elu(Z3 * parameters.Decoder2.Weights + parameters.Decoder2.b);
    Y  = decompSoftmax(Z5);
end

function [aggregated, weights] = semanticAttentionHAN_soft(class_features, params, classRDP)
    N = size(class_features, 1);
    D = size(class_features, 2) / 3;
    hidden_dim = size(params.WeightsClass{1}, 2);
    class_3d = reshape(class_features, N, 3, D);
    class_perm = permute(class_3d, [1 3 2]);
    W_tensor = cat(3, params.WeightsClass{1}, params.WeightsClass{2}, params.WeightsClass{3});
    transformed = pagemtimes(class_perm, W_tensor);
    query = reshape(params.SemanticQuery, hidden_dim, 1, 1);
    scores_3d = pagemtimes(transformed, query);
    scores = reshape(scores_3d, N, 3);

    % Soft bias toward predicted class (same strength as training)
    bias_strength = 1.5;
    nGraphs = N / 3;
    for g = 1:nGraphs
        nodeIdx = (g-1)*3 + (1:3);
        c = classRDP(g);
        scores(nodeIdx, c) = scores(nodeIdx, c) + bias_strength;
    end

    weights = softmax(scores, DataFormat="BC");
    weights_exp = reshape(weights, N, 3, 1);
    aggregated = reshape(sum(class_3d .* weights_exp, 2), N, D);
end

function Y = decompSoftmax(x)
    X = reshape(x, 3, []);
    Y = softmax(X, DataFormat="CB");
    Y = reshape(Y, [], 1);
end

% ---- The remaining helpers (predictClassXGBoost, predict_xgboost_python,
%      predictGAT_helper, modelGAT, buildFeatures, buildFeaturesGAT,
%      dataPlainGNN_pred, preprocessPredictors, graphAttention, elu)
%      are identical to those in predictGATHAN1.m above.
%      Copy them here or extract into a shared file if desired.