function [mse3cases,mre3cases,mae3cases, timeTraining]=train_test_transfergat(EXCEL_FILE,...
    SHEET,DIR_TO_SAVE_TransGAT,seed,doTraining, pltCurves, pltReg)

rng(seed)

if ~exist(DIR_TO_SAVE_TransGAT, 'dir')
    mkdir(DIR_TO_SAVE_TransGAT);
end

nameModel = ['TransGAT_As_3DSym_' SHEET];
nameNheads = ['nHeads_TransGAT_As_3DSym_' SHEET];
nameScalers = ['scalers_TransGAT_As_3DSym_' SHEET];

T = readtable(EXCEL_FILE, 'Sheet', SHEET);
DR1 = table2array(T);
n = size(DR1, 1);
idxSubData = ceil(rand(n, 1) * n);
DR = DR1(idxSubData, :);

X = DR(:, 1:9);
AsoPlainGNN = extractdata(predictAso(X, 10, SHEET));

nSubBatches = 4;
[dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
 labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
 muX, sigsqX] = preprocessAllData(DR, AsoPlainGNN, nSubBatches);

% Always load pretrained GAT scalers (needed for denorm path)
gatDir = 'GAT';
scalersGAT = load(fullfile(gatDir, ['scalers_GAT_As_3DSym_' SHEET '.mat']));
muY_pre = [scalersGAT.muY1, scalersGAT.muY2, scalersGAT.muY3];
sigsqY_pre = [scalersGAT.sigsqY1, scalersGAT.sigsqY2, scalersGAT.sigsqY3];

if doTraining
    % Transfer init from pretrained GAT
    paramGAT = load(fullfile(gatDir, ['GAT_As_3DSym_' SHEET '.mat']));
    numHeadsGAT = load(fullfile(gatDir, ['nHeads_GAT_As_3DSym_' SHEET '.mat']));
    
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 64;
    numInputFeatures = size(XTestPIGNN, 2);
    
    if isfield(paramGAT.parameters, 'Embedding1') && isequal(size(paramGAT.parameters.Embedding1.Weights), [numInputFeatures, numHiddenFeatureMaps1])
        parameters.Embedding1.Weights = dlarray(extractdata(paramGAT.parameters.Embedding1.Weights));
        parameters.Embedding1.b = dlarray(extractdata(paramGAT.parameters.Embedding1.b));
    else
        sz = [numInputFeatures numHiddenFeatureMaps1];
        parameters.Embedding1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numInputFeatures, "double");
        parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);
    end
    if isfield(paramGAT.parameters, 'Embedding2') && isequal(size(paramGAT.parameters.Embedding2.Weights), [numHiddenFeatureMaps1, numHiddenFeatureMaps2])
        parameters.Embedding2.Weights = dlarray(extractdata(paramGAT.parameters.Embedding2.Weights));
        parameters.Embedding2.b = dlarray(extractdata(paramGAT.parameters.Embedding2.b));
    else
        sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
        parameters.Embedding2.Weights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
        parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);
    end
    numHeads = struct;
    if isfield(numHeadsGAT, 'numHeads'), numHeads.attn1 = numHeadsGAT.numHeads.attn1; else, numHeads.attn1 = 4; end
    if isfield(paramGAT.parameters, 'attn1')
        parameters.attn1.Weights.linearWeights = dlarray(extractdata(paramGAT.parameters.attn1.Weights.linearWeights));
        parameters.attn1.Weights.attentionWeights = dlarray(extractdata(paramGAT.parameters.attn1.Weights.attentionWeights));
    else
        sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
        parameters.attn1.Weights.linearWeights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps2, 'double');
        parameters.attn1.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2], 1, 2*numHiddenFeatureMaps2, 'double');
    end
    if isfield(paramGAT.parameters, 'Decoder1') && isequal(size(paramGAT.parameters.Decoder1.Weights), [numHiddenFeatureMaps2, numHiddenFeatureMaps1])
        parameters.Decoder1.Weights = dlarray(extractdata(paramGAT.parameters.Decoder1.Weights));
        parameters.Decoder1.b = dlarray(extractdata(paramGAT.parameters.Decoder1.b));
    else
        sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
        parameters.Decoder1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numHiddenFeatureMaps2, "double");
        parameters.Decoder1.b = initializeZeros([1, numHiddenFeatureMaps1]);
    end
    if isfield(paramGAT.parameters, 'Decoder2') && isequal(size(paramGAT.parameters.Decoder2.Weights), [numHiddenFeatureMaps1, 1])
        parameters.Decoder2.Weights = dlarray(extractdata(paramGAT.parameters.Decoder2.Weights));
        parameters.Decoder2.b = dlarray(extractdata(paramGAT.parameters.Decoder2.b));
    else
        sz = [numHiddenFeatureMaps1 1];
        parameters.Decoder2.Weights = initializeGlorot(sz, 1, numHiddenFeatureMaps1, "double");
        parameters.Decoder2.b = initializeZeros([1, 1]);
    end
    clear paramGAT numHeadsGAT;

    averageGrad = []; averageSqGrad = [];
    if pltCurves
        monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], Info="Epoch", XLabel="Iteration");
        groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);
    else
        monitor = [];
    end

    nbatches = nSubBatches;
    numEpochs = floor(100 / nbatches);
    initialLearnRate = 0.01;
    learnRateDecay = 0.001;
    validationFrequency = 10;
    epoch = 0; iteration = 0; learningRate = initialLearnRate;

    t1=datetime;
    while epoch < numEpochs && ~(pltCurves && monitor.Stop)
        epoch = epoch + 1;
        idx = randperm(nbatches);
        dsTrain = dsTrain(idx, :);
        for j = 1:nbatches
            iteration = iteration + 1;
            TTrain = dsTrain{j, 2};
            XTrainPIGNN = dsTrain{j, 3};
            ATrain = sparse([]);
            nnodesBatchTrain = size(XTrainPIGNN, 1);
            ngraphsBatchTrain = nnodesBatchTrain / 3;
            for iBatch = 1:ngraphsBatchTrain
                A = adjacencyDataTrain(:, :, iBatch);
                ATrain = blkdiag(ATrain, A);
            end
            [loss, gradients] = dlfeval(@modelLossTransfer, parameters, ATrain, TTrain, XTrainPIGNN, numHeads, muY_pre, sigsqY_pre);
            [parameters, averageGrad, averageSqGrad] = adamupdate(parameters, gradients, averageGrad, averageSqGrad, iteration, learningRate);
            if pltCurves
                recordMetrics(monitor, iteration, TrainingLoss=loss);
            end
            if iteration == 1 || mod(iteration, validationFrequency) == 0
                if ~isempty(XValidationPIGNN)
                    YVal_raw = model1FC1GAT1FC_raw(parameters, XValidationPIGNN, AValidation, numHeads, false);
                    nVal = size(YVal_raw, 1) / 3;
                    YVal_frac = YVal_raw;
                    for ii = 1:nVal
                        ii1 = (ii-1)*3 + 1;
                        Yd1 = YVal_raw(ii1,1)*sqrt(sigsqY_pre(1))+muY_pre(1);
                        Yd2 = YVal_raw(ii1+1,1)*sqrt(sigsqY_pre(2))+muY_pre(2);
                        Yd3 = YVal_raw(ii1+2,1)*sqrt(sigsqY_pre(3))+muY_pre(3);
                        s = Yd1+Yd2+Yd3;
                        if s > 0, YVal_frac(ii1:ii1+2,1) = [Yd1;Yd2;Yd3]/s; else, YVal_frac(ii1:ii1+2,1) = 1/3; end
                    end
                    valLoss = mse(YVal_frac, TValidation, DataFormat="BC");
                    if pltCurves
                        recordMetrics(monitor, iteration, ValidationLoss=valLoss);
                    end
                end
            end
            learningRate = initialLearnRate / (1 + learnRateDecay * iteration / nbatches);
        end
        if pltCurves
            updateInfo(monitor, Epoch=epoch + " of " + numEpochs);
            monitor.Progress = 100 * epoch / numEpochs;
        end
    end
    t2=datetime;
    timeTraining=seconds(t2-t1);
    save(fullfile(DIR_TO_SAVE_TransGAT, nameModel), 'parameters');
    save(fullfile(DIR_TO_SAVE_TransGAT, nameNheads), 'numHeads');
    save(fullfile(DIR_TO_SAVE_TransGAT, nameScalers), 'muY', 'sigsqY', 'muX', 'sigsqX');
else
    timeTraining=0;
    loadedModel = load(fullfile(DIR_TO_SAVE_TransGAT, [nameModel '.mat']));
    parameters = loadedModel.parameters;
    loadedHeads = load(fullfile(DIR_TO_SAVE_TransGAT, [nameNheads '.mat']));
    numHeads = loadedHeads.numHeads;
    load(fullfile(DIR_TO_SAVE_TransGAT, [nameScalers '.mat']));
end

% Evaluation: raw → denorm with pretrained scalers → fractional → scale by total As
YTest_raw = model1FC1GAT1FC_raw(parameters, XTestPIGNN, ATest, numHeads, false);
nGraphsTest = size(labelsTest, 1) / 3;
ntest = nGraphsTest;
YTest_frac = YTest_raw;
for i = 1:ntest
    i1 = (i-1)*3 + 1;
    Yd1 = YTest_raw(i1,1)*sqrt(sigsqY_pre(1))+muY_pre(1);
    Yd2 = YTest_raw(i1+1,1)*sqrt(sigsqY_pre(2))+muY_pre(2);
    Yd3 = YTest_raw(i1+2,1)*sqrt(sigsqY_pre(3))+muY_pre(3);
    s = Yd1+Yd2+Yd3;
    if s > 0, YTest_frac(i1:i1+2,1) = [Yd1;Yd2;Yd3]/s; else, YTest_frac(i1:i1+2,1) = 1/3; end
end
YTest = YTest_frac;
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    YTest(i1:i2, 1) = YTest_frac(i1:i2, 1) .* dataAsTest(i, 1);
    labelsTest(i1:i2, 1) = labelsTest(i1:i2, 1) .* AsLabelTest(i, 1);
end

YTest_num = extractdata(YTest);
labelsTest_num = labelsTest;

%% Per-group
mre = []; mae = [];
YAo1 = []; Ypvt1 = []; YAo2 = []; Ypvt2 = []; YAo3 = []; Ypvt3 = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Ytl = labelsTest_num(i1:i2, 1)'; Ypred = YTest_num(i1:i2, 1)';
    [MRE1, MAE1] = computeErrors(Ytl(1), Ypred(1));
    [MRE2, MAE2] = computeErrors(Ytl(2), Ypred(2));
    [MRE3, MAE3] = computeErrors(Ytl(3), Ypred(3));
    mre = [mre; MRE1; MRE2; MRE3]; mae = [mae; MAE1; MAE2; MAE3];
    YAo1 = [YAo1; Ytl(1)]; Ypvt1 = [Ypvt1; Ypred(1)];
    YAo2 = [YAo2; Ytl(2)]; Ypvt2 = [Ypvt2; Ypred(2)];
    YAo3 = [YAo3; Ytl(3)]; Ypvt3 = [Ypvt3; Ypred(3)];
end
MRE_Group = mean(mre); MAE_Group = mean(mae);
MSE_Group = mean((YTest_num - labelsTest_num).^2);

%% TB/LR
mre = []; mae = []; mse_vals = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Ytl = labelsTest_num(i1:i2, 1)'; Ypred = YTest_num(i1:i2, 1)';
    Aopt_tb = 0.5*Ytl(1) + Ytl(2); Apred_tb = 0.5*Ypred(1) + Ypred(2);
    Aopt_lr = 0.5*Ytl(1) + Ytl(3); Apred_lr = 0.5*Ypred(1) + Ypred(3);
    [MRE_tb, MAE_tb] = computeErrors(Aopt_tb, Apred_tb);
    [MRE_lr, MAE_lr] = computeErrors(Aopt_lr, Apred_lr);
    mre = [mre; MRE_tb; MRE_lr]; mae = [mae; MAE_tb; MAE_lr];
    mse_vals = [mse_vals; (Aopt_tb-Apred_tb)^2; (Aopt_lr-Apred_lr)^2];
end
MRE_TBLR = mean(mre); MAE_TBLR = mean(mae); MSE_TBLR = mean(mse_vals);

%% Whole section
mre = []; mae = []; mse_vals = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Aopt = sum(labelsTest_num(i1:i2)); Apred = sum(YTest_num(i1:i2));
    [MRE1, MAE1] = computeErrors(Aopt, Apred);
    mre = [mre; MRE1]; mae = [mae; MAE1]; mse_vals = [mse_vals; (Aopt-Apred)^2];
end
MRE_Total = mean(mre); MAE_Total = mean(mae); MSE_Total = mean(mse_vals);

if pltReg
    BT1 = MLR2([YAo1, Ypvt1], 0); if BT1(1)>1, BT1(1)=1/BT1(1); end
    BT2 = MLR2([YAo2, Ypvt2], 0); if BT2(1)>1, BT2(1)=1/BT2(1); end
    BT3 = MLR2([YAo3, Ypvt3], 0); if BT3(1)>1, BT3(1)=1/BT3(1); end
    pastel_gray = [0.663 0.663 0.663]; pastel_green = [0.537 0.812 0.941]; pastel_orange = [0.992 0.761 0.506];
    figure(9);
    subplot(1,3,1); plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray); hold on; plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange); plot([0;YAo1],BT1(1)*[0;YAo1],'-','Color',pastel_green); grid on; title('Corners');
    subplot(1,3,2); plot([0;YAo2],[0;Ypvt2],'o','Color',pastel_gray); hold on; plot([0;YAo2],[0;YAo2],'-','Color',pastel_orange); plot([0;YAo2],BT2(1)*[0;YAo2],'-','Color',pastel_green); grid on; title('Top-Bottom');
    subplot(1,3,3); plot([0;YAo3],[0;Ypvt3],'o','Color',pastel_gray); hold on; plot([0;YAo3],[0;YAo3],'-','Color',pastel_orange); plot([0;YAo3],BT3(1)*[0;YAo3],'-','Color',pastel_green); grid on; title('Left-Right');
end

mse3cases = [MSE_Total; MSE_TBLR; MSE_Group];
mre3cases = [MRE_Total; MRE_TBLR; MRE_Group];
mae3cases = [MAE_Total; MAE_TBLR; MAE_Group];
end

%% Supporting functions
function [loss, gradients] = modelLossTransfer(parameters, A, TTrain, XTrain, numHeads, muY_pre, sigsqY_pre)
    Y_raw = model1FC1GAT1FC_raw(parameters, XTrain, A, numHeads, true);
    n = size(Y_raw, 1) / 3;
    Y_denorm = Y_raw;
    for i = 1:n
        i1 = (i-1)*3 + 1;
        Y_denorm(i1,1) = Y_raw(i1,1)*sqrt(sigsqY_pre(1))+muY_pre(1);
        Y_denorm(i1+1,1) = Y_raw(i1+1,1)*sqrt(sigsqY_pre(2))+muY_pre(2);
        Y_denorm(i1+2,1) = Y_raw(i1+2,1)*sqrt(sigsqY_pre(3))+muY_pre(3);
    end
    Y_frac = Y_denorm;
    for i = 1:n
        i1 = (i-1)*3 + 1; i2 = i*3;
        s = sum(Y_denorm(i1:i2, 1));
        if s > 0, Y_frac(i1:i2, 1) = Y_denorm(i1:i2, 1)/s; else, Y_frac(i1:i2, 1) = 1/3; end
    end
    loss = mse(Y_frac, TTrain, 'DataFormat', 'BC');
    gradients = dlgradient(dlarray(loss), parameters);
end

function Y = model1FC1GAT1FC_raw(parameters, X, A, numHeads, training)
    Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z1 = dropout(Z1, 0.1, training);
    Z2 = elu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Z2 = dropout(Z2, 0.1, training);
    [Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
    Z3 = elu(Z3) + Z2;
    Z4 = elu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
    Z4 = dropout(Z4, 0.1, training);
    Y = elu(Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b);
end

function y = elu(x)
    y = max(0, x) + (exp(min(0, x)) - 1);
end

function Z = dropout(X, Probability, training)
    if training
        dropoutMask = (rand(size(X), 'like', X) > Probability);
        Z = X .* (1 / (1 - Probability)) .* dropoutMask;
    else
        Z = X;
    end
end

function [outputFeatures, normAttentionCoeff] = graphAttention(inputFeatures, adjacency, weights, numHeads, aggregation)
    szFeatureMaps = size(weights.linearWeights);
    numOutputFeatureMapsPerHead = szFeatureMaps(2) / numHeads;
    linearWeights = reshape(weights.linearWeights, [szFeatureMaps(1), numOutputFeatureMapsPerHead, numHeads]);
    attentionWeights = reshape(weights.attentionWeights, [numOutputFeatureMapsPerHead, 2, numHeads]);
    value = pagemtimes(inputFeatures, linearWeights);
    query = pagemtimes(value, attentionWeights(:, 1, :));
    key = pagemtimes(value, attentionWeights(:, 2, :));
    attentionCoefficients = leakyrelu(query + permute(key, [2, 1, 3]), 0.2);
    attentionCoefficients = attentionCoefficients + (-10e9 * (1 - adjacency));
    normAttentionCoeff = softmax(attentionCoefficients, DataFormat="BCU");
    headOutputFeatures = pagemtimes(normAttentionCoeff, value);
    if strcmp(aggregation, "cat"), outputFeatures = headOutputFeatures(:, :); else, outputFeatures = mean(headOutputFeatures, 3); end
end

function weights = initializeGlorot(sz, numOut, numIn, className)
    if nargin < 4, className = 'single'; end
    Z = 2 * rand(sz, className) - 1;
    bound = sqrt(6 / (numIn + numOut));
    weights = dlarray(bound * Z);
end

function parameter = initializeZeros(sz, className)
    if nargin < 2, className = 'single'; end
    parameter = dlarray(zeros(sz, className));
end

function B = MLR2(D, inter)
    n = size(D, 1); p = size(D, 2);
    if inter == 1, X = [ones(n, 1), D(:, 1:p-1)]; else, X = D(:, 1:p-1); end
    Y = D(:, p);
    B = (X' * X) \ (X' * Y);
end

function Aso3 = predictAso(X, nbatches, SHEET)
    Ccx = 50; Ccy = 50;
    b = X(:,1); h = X(:,2); fcu = X(:,3); poc = X(:,4);
    Pu = X(:,5); ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
    Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx); MxbMyh = 0.5*(Mxh+Myb);
    features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
    features2 = [Mxh, fcu, poc, Pu, ex, Mx];
    features3 = [Myb, fcu, poc, Pu, ey, My];
    elements = [1 2 3; 2 3 1]; numNodesGNN = 3;
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements, 2)
        nodesForElement = elements(:, i);
        for node = nodesForElement, adjacency(nodesForElement, node) = 1; end
    end
    gatDir = 'GAT';
    paramGAT = load(fullfile(gatDir, ['GAT_As_3DSym_' SHEET '.mat']));
    numHeadsGAT = load(fullfile(gatDir, ['nHeads_GAT_As_3DSym_' SHEET '.mat']));
    scalersGAT = load(fullfile(gatDir, ['scalers_GAT_As_3DSym_' SHEET '.mat']));
    muX = scalersGAT.muX; sigsqX = scalersGAT.sigsqX;
    muY1 = scalersGAT.muY1; sigsqY1 = scalersGAT.sigsqY1;
    muY2 = scalersGAT.muY2; sigsqY2 = scalersGAT.sigsqY2;
    muY3 = scalersGAT.muY3; sigsqY3 = scalersGAT.sigsqY3;
    [~, XTest] = dataPlainGNN_pred(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX);
    n = size(X, 1); ngraphsBatch = fix(n / nbatches); nnodesBatch = ngraphsBatch * 3;
    Aso3 = dlarray([]);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatch + 1; i2 = i*nnodesBatch;
        if i == nbatches
            ngraphsBatchFinal = n - (i-1)*ngraphsBatch;
            A = sparse([]); for j = 1:ngraphsBatchFinal, A = blkdiag(A, adjacency); end
            ds = XTest(i1:end, :);
        else
            A = sparse([]); for j = 1:ngraphsBatch, A = blkdiag(A, adjacency); end
            ds = XTest(i1:i2, :);
        end
        Aso3Batch = GNNAsModel2FC1GAT2FC(paramGAT.parameters, ds, A, numHeadsGAT.numHeads);
        Aso3 = cat(1, Aso3, Aso3Batch);
    end
    for i = 1:n
        i1 = (i-1)*3 + 1;
        Aso3(i1,1) = Aso3(i1,1)*sqrt(sigsqY1) + muY1;
        Aso3(i1+1,1) = Aso3(i1+1,1)*sqrt(sigsqY2) + muY2;
        Aso3(i1+2,1) = Aso3(i1+2,1)*sqrt(sigsqY3) + muY3;
    end
end

function Y = GNNAsModel2FC1GAT2FC(parameters, X, A, numHeads)
    Z1 = elu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = elu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    [Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
    Z3 = relu(Z3);
    Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
    Y = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

function [ATest, XTest] = dataPlainGNN_pred(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX)
    numObservations = size(features1, 1); numFeatures = size(features1, 2);
    adjacency = repmat(adjacency, [1 1 numObservations]);
    DataX = zeros(numNodesGNN, numFeatures, numObservations);
    for i = 1:numObservations, DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)]; end
    [ATest, XTest] = preprocessDataAsPlainGNN(adjacency, DataX);
    XTest = dlarray((XTest - muX) ./ sqrt(sigsqX));
end

function [adjacency, features] = preprocessDataAsPlainGNN(adjacencyData, XData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
end

function [adjacency, features, labels] = preprocessData(adjacencyData, XData, YData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
    labels = [];
    for i = 1:size(adjacencyData, 3), labels = [labels; YData(i, :)']; end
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

function [dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
          labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
          muX, sigsqX] = preprocessAllData(DR, AsoPlainGNN, nbatches)
    X = DR(:, 1:9); n = size(DR, 1);
    Y1 = []; AsGNN = []; AsData = []; Xe = []; u1L = [];
    for j = 1:n
        YAs3 = [DR(j,10)*DR(j,13)^2*pi/4, 2*DR(j,11)*DR(j,14)^2*pi/4, 2*DR(j,12)*DR(j,15)^2*pi/4];
        As3 = YAs3 / sum(YAs3);
        if sum(As3) > 0
            j1 = (j-1)*3 + 1;
            AsGNN(end+1) = sum(AsoPlainGNN(j1:j1+2, 1));
            AsData(end+1, 1) = sum(YAs3);
            Xe(end+1, :) = X(j, :);
            u1L(:, end+1) = As3';
            Y1 = [Y1; As3];
        end
    end
    n = size(Xe, 1);
    muY = [0 0 0]; sigsqY = [1 1 1];
    [idxTrain, idxValidation, idxTest] = trainingPartitions(n, [0.7 0.15 0.15]);
    Cc = 50; b = Xe(:,1); h = Xe(:,2); ex = Xe(:,6); ey = Xe(:,7); Mx = Xe(:,8); My = Xe(:,9);
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My); Mxh = Mx./(h-Cc); Myb = My./(b-Cc); MxbMyh = 0.5*(Mxh+Myb);
    fcu = Xe(:,3); poc = Xe(:,4); Pu = Xe(:,5);
    features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
    features2 = [Mxh, fcu, poc, Pu, ex, Mx];
    features3 = [Myb, fcu, poc, Pu, ey, My];
    numNodesGNN = 3; numFeatures = size(features1, 2);
    DataX = zeros(numNodesGNN, numFeatures, n);
    for i = 1:n, DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)]; end
    elements = [1 2 3; 2 3 1]; adjacency = zeros(numNodesGNN);
    for i = 1:size(elements, 2)
        nodesForElement = elements(:, i);
        for node = nodesForElement, adjacency(nodesForElement, node) = 1; end
    end
    adjacency = repmat(adjacency, [1 1 n]);
    adjacencyDataTrain = adjacency(:,:,idxTrain);
    DataXTrain = DataX(:,:,idxTrain); AsDataTrain = u1L(:, idxTrain)';
    [~, XTrain, labelsTrain] = preprocessData(adjacencyDataTrain, DataXTrain, AsDataTrain);
    [AValidation, XValidation, labelsValidation] = preprocessData(adjacency(:,:,idxValidation), DataX(:,:,idxValidation), u1L(:, idxValidation)');
    [ATest, XTest, labelsTest] = preprocessData(adjacency(:,:,idxTest), DataX(:,:,idxTest), u1L(:, idxTest)');
    muX = mean(XTrain); sigsqX = var(XTrain, 1);
    XTrain = (XTrain - muX)./sqrt(sigsqX);
    XValidation = (XValidation - muX)./sqrt(sigsqX);
    XTest = (XTest - muX)./sqrt(sigsqX);
    XTestPIGNN = dlarray(XTest); XValidationPIGNN = dlarray(XValidation); TValidation = labelsValidation;
    dataAsTest = AsGNN(idxTest)'; AsLabelTest = AsData(idxTest);
    ngraphsTrain = size(XTrain, 1) / 3;
    ngraphsBatchTrain = fix(ngraphsTrain / nbatches);
    nnodesBatchTrain = ngraphsBatchTrain * 3;
    dsTrain = cell(nbatches, 3);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatchTrain + 1; i2 = i*nnodesBatchTrain;
        dsTrain{i, 1} = []; dsTrain{i, 2} = labelsTrain(i1:i2, :); dsTrain{i, 3} = dlarray(XTrain(i1:i2, :));
    end
end

function varargout = trainingPartitions(numObservations, splits)
    numPartitions = numel(splits);
    varargout = cell(1, numPartitions);
    idx = randperm(numObservations); idxEnd = 0;
    for i = 1:numPartitions-1
        idxStart = idxEnd + 1;
        idxEnd = idxStart + floor(splits(i)*numObservations) - 1;
        varargout{i} = idx(idxStart:idxEnd);
    end
    varargout{end} = idx(idxEnd+1:end);
end

function [mre, mae] = computeErrors(Aopt, Apred)
    mae = abs(Aopt - Apred);
    if Aopt > 0, mre = mae / Aopt; else, mre = double(Apred > 0); end
    if isdlarray(mre), mre = extractdata(mre); end
    if isdlarray(mae), mae = extractdata(mae); end
end
