function [mse3cases,mre3cases,mae3cases,timeTraining]=train_test_pigat(EXCEL_FILE,...
    SHEET,DIR_TO_SAVE,seed,doTraining,pltCurves,pltReg)

% Physics-informed Sequential Graph Attention Network (PIGAT)
% for rebar optimization in 3D-symmetric rectangular concrete columns.
% SeqGAT architecture + the same biaxial moment-resistance physics loss
% used in the latest PIHAN.

% Physics loss hyperparameters (same defaults as latest PIHAN)
warmUpEpochs   = 10;
NrampUpEpochs  = 80;
fullEpochs     = 100;
lambdaU        = 1;
lambdaM_base   = 1e-5;
Es             = 200e3;
ecu            = 0.0035;
Cc             = 50;
dvs            = 10;
minSep         = 25;

rng(seed)

if ~exist(DIR_TO_SAVE, 'dir')
    mkdir(DIR_TO_SAVE);
end

nameModel  = ['PIGAT_As_3DSym_' SHEET];
nameNheads = ['nHeads_PIGAT_As_3DSym_' SHEET];
nameScalers= ['scalers_PIGAT_As_3DSym_' SHEET];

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
 muX, sigsqX, XBCTrainAll, pdeCoeffsTrainAll] = preprocessAllData(DR, AsoPlainGNN, nSubBatches);

if doTraining
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 32;
    numInputFeatures = size(XTestPIGNN, 2);

    sz = [numInputFeatures numHiddenFeatureMaps1];
    parameters.Embedding1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numInputFeatures, "double");
    parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);

    numHeads = struct; numHeads.attn1 = 4;
    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
    parameters.attn1.Weights.linearWeights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps2, 'double');
    parameters.attn1.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2], 1, 2*numHiddenFeatureMaps2, 'double');

    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
    parameters.Decoder1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numHiddenFeatureMaps2, "double");
    parameters.Decoder1.b = initializeZeros([1, numHiddenFeatureMaps1]);

    sz = [numHiddenFeatureMaps1 1];
    parameters.Decoder2.Weights = initializeGlorot(sz, 1, numHiddenFeatureMaps1, "double");
    parameters.Decoder2.b = initializeZeros([1, 1]);

    averageGrad = []; averageSqGrad = [];
    if pltCurves
        monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], Info="Epoch", XLabel="Iteration");
        groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);
    else
        monitor = [];
    end

    nbatches = nSubBatches;
    numEpochs = floor(800 / nbatches);
    initialLearnRate = 0.01;
    learnRateDecay = 0.001;
    validationFrequency = 10;
    epoch = 0; iteration = 0; learningRate = initialLearnRate;

    t1 = datetime;
    while epoch < numEpochs && ~(pltCurves && monitor.Stop)
        epoch = epoch + 1;
        idx = randperm(nbatches);
        dsTrain = dsTrain(idx, :);
        for j = 1:nbatches
            iteration = iteration + 1;
            TTrain       = dsTrain{j, 2};
            XTrainPIGNN  = dsTrain{j, 3};
            XBCTrain     = dsTrain{j, 4};
            pdeCoeffsTrain = dsTrain{j, 5};

            ATrain = sparse([]);
            nnodesBatchTrain = size(XTrainPIGNN, 1);
            ngraphsBatchTrain = nnodesBatchTrain / 3;
            for iBatch = 1:ngraphsBatchTrain
                A = adjacencyDataTrain(:, :, iBatch);
                ATrain = blkdiag(ATrain, A);
            end

            % Physics-informed loss (biaxial moment resistance)
            [loss, gradients] = dlfeval(@modelLossPhysics, parameters, ...
                XBCTrain, ATrain, TTrain, XTrainPIGNN, pdeCoeffsTrain, numHeads, ...
                epoch, warmUpEpochs, NrampUpEpochs, fullEpochs, ...
                lambdaU, lambdaM_base, Es, ecu, Cc, dvs, minSep);

            [parameters, averageGrad, averageSqGrad] = adamupdate(parameters, gradients, averageGrad, averageSqGrad, iteration, learningRate);

            if pltCurves
                recordMetrics(monitor, iteration, TrainingLoss=loss);
            end
            if iteration == 1 || mod(iteration, validationFrequency) == 0
                if ~isempty(XValidationPIGNN)
                    YValidation = model1FC1GAT1FC(parameters, XValidationPIGNN, AValidation, numHeads, false);
                    valLoss = mse(YValidation, TValidation, DataFormat="BC");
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
    t2 = datetime;
    timeTraining = seconds(t2-t1);
    save(fullfile(DIR_TO_SAVE, nameModel), 'parameters');
    save(fullfile(DIR_TO_SAVE, nameNheads), 'numHeads');
    save(fullfile(DIR_TO_SAVE, nameScalers), 'muY', 'sigsqY', 'muX', 'sigsqX');
else
    timeTraining = 0;
    loadedModel = load(fullfile(DIR_TO_SAVE, [nameModel '.mat']));
    parameters = loadedModel.parameters;
    loadedHeads = load(fullfile(DIR_TO_SAVE, [nameNheads '.mat']));
    numHeads = loadedHeads.numHeads;
    load(fullfile(DIR_TO_SAVE, [nameScalers '.mat']));
end

%% Test
YTest = model1FC1GAT1FC(parameters, XTestPIGNN, ATest, numHeads, false);
nGraphsTest = size(labelsTest, 1) / 3;
ntest = nGraphsTest;
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    YTest(i1:i2, 1) = YTest(i1:i2, 1) .* dataAsTest(i, 1);
    labelsTest(i1:i2, 1) = labelsTest(i1:i2, 1) .* AsLabelTest(i, 1);
end

YTest_num = extractdata(YTest);
labelsTest_num = labelsTest;

%% Per-group metrics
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

%% TB/LR (half corners)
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
YAo_sec = []; Ypvt_sec = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Aopt = sum(labelsTest_num(i1:i2)); Apred = sum(YTest_num(i1:i2));
    [MRE1, MAE1] = computeErrors(Aopt, Apred);
    mre = [mre; MRE1]; mae = [mae; MAE1]; mse_vals = [mse_vals; (Aopt-Apred)^2];
    YAo_sec = [YAo_sec; Aopt]; Ypvt_sec = [Ypvt_sec; Apred];
end
MRE_Total = mean(mre); MAE_Total = mean(mae); MSE_Total = mean(mse_vals);

if pltReg
    BT1 = MLR2([YAo1, Ypvt1], 0); if BT1(1)>1, BT1(1)=1/BT1(1); end
    BT2 = MLR2([YAo2, Ypvt2], 0); if BT2(1)>1, BT2(1)=1/BT2(1); end
    BT3 = MLR2([YAo3, Ypvt3], 0); if BT3(1)>1, BT3(1)=1/BT3(1); end
    BT_sec = MLR2([YAo_sec, Ypvt_sec], 0); if BT_sec(1)>1, BT_sec(1)=1/BT_sec(1); end
    pastel_gray = [0.663 0.663 0.663]; pastel_green = [0.537 0.812 0.941]; pastel_orange = [0.992 0.761 0.506];
    figure(9);
    subplot(1,3,1); plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray); hold on; plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange); plot([0;YAo1],BT1(1)*[0;YAo1],'-','Color',pastel_green); grid on; title('Corners');
    subplot(1,3,2); plot([0;YAo2],[0;Ypvt2],'o','Color',pastel_gray); hold on; plot([0;YAo2],[0;YAo2],'-','Color',pastel_orange); plot([0;YAo2],BT2(1)*[0;YAo2],'-','Color',pastel_green); grid on; title('Top-Bottom');
    subplot(1,3,3); plot([0;YAo3],[0;Ypvt3],'o','Color',pastel_gray); hold on; plot([0;YAo3],[0;YAo3],'-','Color',pastel_orange); plot([0;YAo3],BT3(1)*[0;YAo3],'-','Color',pastel_green); grid on; title('Left-Right');
    figure(11); plot([0;YAo_sec],[0;Ypvt_sec],'o','Color',pastel_gray); hold on; plot([0;YAo_sec],[0;YAo_sec],'-','Color',pastel_orange); plot([0;YAo_sec],BT_sec(1)*[0;YAo_sec],'-','Color',pastel_green); grid on; title('Whole section');
end

mse3cases = [MSE_Total; MSE_TBLR; MSE_Group];
mre3cases = [MRE_Total; MRE_TBLR; MRE_Group];
mae3cases = [MAE_Total; MAE_TBLR; MAE_Group];
end

%% ======================== Physics-informed loss (adapted for SeqGAT) ========================
function [loss, gradients] = modelLossPhysics(parameters, ...
    XBCTrain, A, TTrain, XTrain, pdeCoeffs, numHeads, epoch, ...
    warmUpEpochs, NrampUpEpochs, fullEpochs, lambdaU, lambdaM_base, ...
    Es, ecu, Cc, dvs, minSep)

    U_norm = model1FC1GAT1FC(parameters, XTrain, A, numHeads, true);

    nmodels = size(pdeCoeffs, 2);
    U_denorm = U_norm;
    LossMRatio = 0;

    for nm = 1:nmodels
        idx = (nm-1)*3 + (1:3);
        Xnm = XBCTrain([(nm-1)*2+1:(nm-1)*2+2]', 1); %#ok<NASGU>

        M11 = pdeCoeffs(1, nm);
        M21 = pdeCoeffs(2, nm);
        L   = pdeCoeffs(3, nm); %#ok<NASGU>
        EI  = pdeCoeffs(4, nm); %#ok<NASGU>
        b   = pdeCoeffs(5, nm);
        h   = pdeCoeffs(6, nm);
        fcu = pdeCoeffs(7, nm);
        Pu  = -pdeCoeffs(8, nm);
        Aso = pdeCoeffs(9, nm);

        U_denorm(idx,1) = U_norm(idx,1) .* Aso;

        %% ISR geometry
        bp = b - 2*Cc - 2*dvs;
        hp = h - 2*Cc - 2*dvs;

        AsC  = U_denorm((nm-1)*3+1, 1);
        tw0  = (AsC/4).^0.5;
        asb0 = (tw0.^2).*2;
        ast0 = 2 .* asb0;

        AsTB = (U_denorm((nm-1)*3+2, 1))*0.5;
        tw1  = AsTB / (bp - 2*minSep);
        asb1 = tw1 .* bp;
        ast1 = 2 .* asb1;

        AsLR = (U_denorm((nm-1)*3+3, 1))*0.5;
        tw2  = AsLR / (hp - 2*minSep);
        asb2 = tw2 .* hp;
        ast2 = 2 .* asb2;

        %% X-direction
        yi1 = distrColRecISRtDLarray(h, Cc, tw1, minSep);
        di1 = 0.5 * h - yi1;
        f11 = (asb1+asb0).*di1(1) + ast2.*di1(2) + ast2.*di1(3) + ...
              ast2.*di1(4) + ast2.*di1(5) + (asb1+asb0).*di1(6);
        f21 = Pu - Es * ecu * (ast0 + ast1 + ast2);
        f31 = 0.45 .* b .* fcu;
        root1 = sqrt(f21.^2 + 4.*f31.*Es.*ecu.*f11);
        s1 = (f21 + root1) ./ (2 .* f31);

        yfr1 = [-(0.5 .* h - 0.5 .* s1); -yi1];
        Fr1 = [-f31 .* s1; ...
               Es * ecu .* (di1./s1 - 1) .* [(asb1+asb0); ast2; ast2; ast2; ast2; (asb1+asb0)]];
        Mr1 = sum(Fr1 .* yfr1);
        Mxratio = M11 / Mr1;

        %% Y-direction
        yi2 = distrColRecISRtDLarray(b, Cc, tw2, minSep);
        di2 = 0.5 * b - yi2;
        f12 = (asb2+asb0).*di2(1) + ast1.*di2(2) + ast1.*di2(3) + ...
              ast1.*di2(4) + ast1.*di2(5) + (asb2+asb0).*di2(6);
        f22 = Pu - Es * ecu * (ast0 + ast1 + ast2);
        f32 = 0.45 .* h .* fcu;
        root2 = sqrt(f22.^2 + 4.*f32.*Es.*ecu.*f12);
        s2 = (f22 + root2) ./ (2 .* f32);

        yfr2 = [-(0.5 .* b - 0.5 .* s2); -yi2];
        Fr2 = [-f32 .* s2; ...
               Es * ecu .* (di2./s2 - 1) .* [(asb2+asb0); ast1; ast1; ast1; ast1; (asb2+asb0)]];
        Mr2 = sum(Fr2 .* yfr2);
        Myratio = M21 / Mr2;

        %% Biaxial residual
        Mxyratio = Mxratio + Myratio;
        MxyTarget = zeros(size(Mxyratio), "like", Mxyratio);
        lossMxyrMSE = mse(Mxyratio, MxyTarget);
        LossMRatio = LossMRatio + lossMxyrMSE / nmodels;
    end

    avLossBC = mse(U_norm, TTrain, 'DataFormat', 'BC');
    LossBC = lambdaU * avLossBC;

    warmUpEpochsMr  = warmUpEpochs(1);
    NrampUpEpochsMr = NrampUpEpochs(1);
    fullEpochsMr    = fullEpochs(1);

    if epoch < warmUpEpochsMr
        loss = LossBC;
    elseif epoch < NrampUpEpochsMr
        lambdaM = lambdaM_base - lambdaM_base / (NrampUpEpochsMr - warmUpEpochsMr) * (epoch - warmUpEpochsMr);
        LossMRatio = lambdaM * LossMRatio;
        loss = LossBC + LossMRatio;
    elseif epoch < fullEpochsMr
        lambdaM = 0.0;
        LossMRatio = lambdaM * LossMRatio;
        loss = LossBC + LossMRatio;
    else
        loss = LossBC;
    end

    loss = dlarray(loss);
    gradients = dlgradient(loss, parameters);
end

function [distrRebar] = distrColRecISRtDLarray(h, hrec, t, minSep)
    nISR = 4;
    dvs = 10;
    hp = h - 2*hrec - 2*dvs;
    dLt2 = (hp - 2*minSep) / nISR;
    distrRebar = dlarray([-0.5*hp + 0.5*t;
                          -0.5*hp + 0.5*t + minSep + dLt2*0 + dLt2*0.5;
                          -0.5*hp + 0.5*t + minSep + dLt2*1 + dLt2*0.5;
                          -0.5*hp + 0.5*t + minSep + dLt2*2 + dLt2*0.5;
                          -0.5*hp + 0.5*t + minSep + dLt2*3 + dLt2*0.5;
                          0.5*hp - 0.5*t]);
end

%% ======================== SeqGAT model ========================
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
    X = reshape(x, 3, []);
    Y = softmax(X, DataFormat="CB");
    Y = reshape(Y, [], 1);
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

%% ======================== Pretrained GAT As predictor ========================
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
    n = size(X, 1);
    ngraphsBatch = fix(n / nbatches);
    nnodesBatch = ngraphsBatch * 3;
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

%% ======================== Extended preprocessing (adds XBC + pdeCoeffs) ========================
function [dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
          labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
          muX, sigsqX, XBCTrainAll, pdeCoeffsTrainAll] = preprocessAllData(DR, AsoPlainGNN, nbatches)

    X = DR(:, 1:9); n = size(DR, 1);
    Y1 = []; AsGNN = []; AsData = []; Xe = []; u1L = [];
    fcu = []; b = []; h = []; Pu1 = []; L = []; Mxy = []; EI = [];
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
            fcu(end+1) = DR(j,3);
            b(end+1) = DR(j,1);
            h(end+1) = DR(j,2);
            Pu1(end+1) = DR(j,5);
            Mux1 = DR(j,8); Mux2 = DR(j,9);
            L(end+1) = 3000;
            Mxy(:, end+1) = [Mux1; Mux2];
            Ic = b(end)*h(end)^3/12;
            Ec = (3.46*sqrt(fcu(end)) + 3.21)*1e3;
            EI(end+1) = Ec*Ic;
        end
    end
    n = size(Xe, 1);
    muY = [0 0 0]; sigsqY = [1 1 1];
    [idxTrain, idxValidation, idxTest] = trainingPartitions(n, [0.7 0.15 0.15]);

    % Node features
    Cc = 50; b = Xe(:,1); h = Xe(:,2); ex = Xe(:,6); ey = Xe(:,7); Mx = Xe(:,8); My = Xe(:,9);
    exy = 0.5*(ex+ey); Mxy_node = 0.5*(Mx+My); Mxh = Mx./(h-Cc); Myb = My./(b-Cc); MxbMyh = 0.5*(Mxh+Myb);
    features1 = [MxbMyh, Xe(:,4:5), exy, Mxy_node];
    features2 = [Mxh, Xe(:,4:5), ex, Mx];
    features3 = [Myb, Xe(:,4:5), ey, My];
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

    % PDE coefficients for physics loss (train only)
    dataMTrain = Mxy(:, idxTrain);
    dataLTrain = L(idxTrain);
    dataPuTrain = Pu1(idxTrain);
    dataEITrain = EI(idxTrain);
    databTrain = b(idxTrain);
    datahTrain = h(idxTrain);
    datafcuTrain = fcu(idxTrain);
    dataAsTrain = AsGNN(idxTrain);
    pdeCoeffsTrainAll = dlarray([dataMTrain; dataLTrain; dataEITrain; databTrain; ...
                                 datahTrain; datafcuTrain; dataPuTrain; dataAsTrain], "BC");

    % XBC for physics (simplified; used only for indexing in loss)
    x0L = [10*ones(1,n); (L-10)];
    XBC = zeros(n, 2, 2);
    for ii = 1:n
        for jj = 1:2
            XBC(ii, jj, jj) = x0L(jj, ii);
        end
    end
    XBC = double(permute(XBC, [2 3 1]));
    XBCTrainAll = preprocessDataXBC(XBC(:,:,idxTrain), 2);
    XBCTrainAll = dlarray(XBCTrainAll);

    % Batch the training data
    ngraphsTrain = size(XTrain, 1) / 3;
    ngraphsBatchTrain = fix(ngraphsTrain / nbatches);
    nnodesBatchTrain = ngraphsBatchTrain * 3;
    nBCBatchTrain = ngraphsBatchTrain * 2;
    dsTrain = cell(nbatches, 5);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatchTrain + 1; i2 = i*nnodesBatchTrain;
        i11 = (i-1)*nBCBatchTrain + 1; i21 = i*nBCBatchTrain;
        i12 = (i-1)*ngraphsBatchTrain + 1; i22 = i*ngraphsBatchTrain;
        dsTrain{i, 1} = [];
        dsTrain{i, 2} = labelsTrain(i1:i2, :);
        dsTrain{i, 3} = dlarray(XTrain(i1:i2, :));
        dsTrain{i, 4} = XBCTrainAll(i11:i21, :);
        dsTrain{i, 5} = pdeCoeffsTrainAll(:, i12:i22);
    end
end

function [features] = preprocessDataXBC(XBCData, NBC)
    features = [];
    for i = 1:size(XBCData, 3)
        X = XBCData(1:NBC, 1:NBC, i);
        X = diag(X);
        features = [features; X];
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
