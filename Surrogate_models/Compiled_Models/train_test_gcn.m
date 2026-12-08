function [mse3cases,mre3cases,mae3cases,timeTraining]=train_test_gcn(EXCEL_FILE,...
    SHEET,DIR_TO_SAVE_GCN,seed,doTraining, pltCurves, pltReg)

rng(seed)

if ~exist(DIR_TO_SAVE_GCN, 'dir')
    mkdir(DIR_TO_SAVE_GCN);
end

nameModel = ['GCN_As_3DSym_' SHEET];
nameScalers = ['scalers_GCN_As_3DSym_' SHEET];

T = readtable(EXCEL_FILE, 'Sheet', SHEET);
DR1 = table2array(T);

n = size(DR1, 1);
idxSubData = ceil(rand(n, 1) * n);
DR = DR1(idxSubData, :);
n = size(DR, 1);

numObservations = n;
j = 0;
Y1 = [];
X = [];
for i = 1:numObservations
    if sum(DR(i,10:12)) > 0
        j = j + 1;
        As3(j,:) = [DR(i,10).*DR(i,13).^2*pi/4, ...
                    2*DR(i,11).*DR(i,14).^2*pi/4, ...
                    2*DR(i,12).*DR(i,15).^2*pi/4];
        Y1 = [Y1; As3(j,:)];
        X(j,:) = DR(i,1:9);
    end
end

Y1_norm = Y1(:,1);
Y2_norm = Y1(:,2);
Y3_norm = Y1(:,3);

targetNorm = true;
if targetNorm
    muY1 = mean(Y1_norm); sigsqY1 = var(Y1_norm,1);
    muY2 = mean(Y2_norm); sigsqY2 = var(Y2_norm,1);
    muY3 = mean(Y3_norm); sigsqY3 = var(Y3_norm,1);
else
    muY1 = 0; muY2 = 0; muY3 = 0;
    sigsqY1 = 1; sigsqY2 = 1; sigsqY3 = 1;
end
Y1(:,1) = (Y1_norm - muY1)./sqrt(sigsqY1);
Y1(:,2) = (Y2_norm - muY2)./sqrt(sigsqY2);
Y1(:,3) = (Y3_norm - muY3)./sqrt(sigsqY3);

YN1 = Y1(:,1); YN2 = Y1(:,2); YN3 = Y1(:,3);

elements = [1 2 3; 2 3 1];
numNodesGNN = 3;
adjacency = zeros(numNodesGNN);
for i = 1:size(elements,2)
    nodesForElement = elements(:,i);
    for node = nodesForElement
        adjacency(nodesForElement, node) = 1;
    end
end

Cc = 50;
b = X(:,1); h = X(:,2);
ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
exy = 0.5.*(ex+ey); Mxy = 0.5.*(Mx+My);
Mxh = Mx./(h-Cc); Myb = My./(b-Cc); MxbMyh = 0.5.*(Mxh+Myb);

features1 = [MxbMyh, X(:,3:5), exy, Mxy];
features2 = [Mxh,    X(:,3:5), ex,  Mx];
features3 = [Myb,    X(:,3:5), ey,  My];

[ATrain,AValidation,ATest,adjacencyDataTrain,adjacencyDataValidation,...
 adjacencyDataTest,XTrain,XValidation,XTest,labelsTrain,labelsValidation,...
 labelsTest,muX,sigsqX] = dataPlainGNN(features1,features2,features3,YN1,...
 YN2,YN3,adjacency,numNodesGNN);

if doTraining
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numInputFeatures = size(XTrain,2);
    
    sz = [numInputFeatures numHiddenFeatureMaps1];
    parameters.Embedding1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numInputFeatures, "double");
    parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);

    numHiddenFeatureMaps2 = 64;
    sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
    parameters.Embedding2.Weights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
    parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);

    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
    parameters.mult1.Weights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps2, "double");

    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
    parameters.Decoder1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numHiddenFeatureMaps2, "double");
    parameters.Decoder1.b = initializeZeros([1, numHiddenFeatureMaps1]);

    sz = [numHiddenFeatureMaps1, 1];
    parameters.Decoder2.Weights = initializeGlorot(sz, 1, numHiddenFeatureMaps1, "double");
    parameters.Decoder2.b = initializeZeros([1, 1]);

    XTrain = dlarray(XTrain);
    XValidation = dlarray(XValidation);
    TTrain = labelsTrain;
    TValidation = labelsValidation;

    initialLearnRate = 0.02;
    learnRateDecay = 0.001;
    nbatches = 4;
    numEpochs = 600 / nbatches;
    ngraphsTrain = size(XTrain,1)/3;
    ngraphsBatchTrain = fix(ngraphsTrain/nbatches);
    nnodesBatchTrain = ngraphsBatchTrain*3;
    
    dsTrain = cell(nbatches,2);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatchTrain+1;
        i2 = i*nnodesBatchTrain;
        dsTrain{i,1} = XTrain(i1:i2,:);
        dsTrain{i,2} = TTrain(i1:i2,:);
    end

    validationFrequency = 10;
    trailingAvg = []; trailingAvgSq = [];
    
    if pltCurves
        monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], Info="Epoch", XLabel="Iteration");
        groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);
    else
        monitor = [];
    end
    
    t1=datetime;
    epoch = 0; iteration = 0;
    learningRate = initialLearnRate / sqrt(nbatches);
    while epoch < numEpochs && ~(pltCurves && monitor.Stop)
        epoch = epoch + 1;
        for j = 1:nbatches
            iteration = iteration + 1;
            XTrain = dsTrain{j,1};
            TTrain = dsTrain{j,2};
            ATrain = sparse([]);
            ngraphsBatchTrain = nnodesBatchTrain/3;
            for i = 1:ngraphsBatchTrain
                A = adjacencyDataTrain(:,:,i);
                ATrain = blkdiag(ATrain, A);
            end
            [loss(epoch), gradients] = dlfeval(@modelLoss1Fc1Conv1Fc, parameters, XTrain, ATrain, TTrain);
            [parameters, trailingAvg, trailingAvgSq] = adamupdate(parameters, gradients, trailingAvg, trailingAvgSq, iteration, learningRate);
            if pltCurves
                recordMetrics(monitor, iteration, TrainingLoss=loss(epoch));
            end
            if iteration == 1 || mod(iteration, validationFrequency) == 0
                YValidation = model1GCN1FC(parameters, XValidation, AValidation);
                lossValidation(epoch) = mse(YValidation, TValidation, DataFormat="BC");
                if pltCurves
                    recordMetrics(monitor, iteration, ValidationLoss=lossValidation(epoch));
                end
            end
        end
        idx = randperm(nbatches);
        dsTrain = dsTrain(idx, :);
        if pltCurves
            updateInfo(monitor, Epoch=(epoch + " of " + numEpochs));
            monitor.Progress = 100*(epoch/numEpochs);
        end
        learningRate = initialLearnRate / (1 + learnRateDecay*epoch);
    end
    t2=datetime;
    timeTraining=seconds(t2-t1);
    save(fullfile(DIR_TO_SAVE_GCN, nameModel), 'parameters');
    save(fullfile(DIR_TO_SAVE_GCN, nameScalers), 'muY1', 'sigsqY1', 'muY2', 'sigsqY2', 'muY3', 'sigsqY3', 'muX', 'sigsqX');
else
    timeTraining=0;
    paramGCN = load(fullfile(DIR_TO_SAVE_GCN, [nameModel '.mat']));
    load(fullfile(DIR_TO_SAVE_GCN, [nameScalers '.mat']));
    parameters = paramGCN.parameters;
end

nGraphsTest = size(XTest,1)/3;
ntest = nGraphsTest;
YTest = model1GCN1FC(parameters, XTest, ATest);

% Denormalize
for i = 1:ntest
    i1 = (i-1)*3+1; i2 = i*3;
    YTest(i1,1) = YTest(i1,1)*sqrt(sigsqY1) + muY1;
    YTest(i1+1,1) = YTest(i1+1,1)*sqrt(sigsqY2) + muY2;
    YTest(i2,1) = YTest(i2,1)*sqrt(sigsqY3) + muY3;
    labelsTest(i1,1) = labelsTest(i1,1)*sqrt(sigsqY1) + muY1;
    labelsTest(i1+1,1) = labelsTest(i1+1,1)*sqrt(sigsqY2) + muY2;
    labelsTest(i2,1) = labelsTest(i2,1)*sqrt(sigsqY3) + muY3;
end

%% Metrics - Per rebar group
mre = []; mae = [];
YAo1 = []; Ypvt1 = []; YAo2 = []; Ypvt2 = []; YAo3 = []; Ypvt3 = [];
for i = 1:ntest
    i1 = (i-1)*numNodesGNN+1; i2 = i*numNodesGNN;
    Ytl = labelsTest(i1:i2,1)';
    Ypred = YTest(i1:i2,1)';
    [MRE1, MAE1] = computeErrors(Ytl(1), Ypred(1));
    [MRE2, MAE2] = computeErrors(Ytl(2), Ypred(2));
    [MRE3, MAE3] = computeErrors(Ytl(3), Ypred(3));
    mre = [mre; MRE1; MRE2; MRE3];
    mae = [mae; MAE1; MAE2; MAE3];
    YAo1 = [YAo1; Ytl(1)]; Ypvt1 = [Ypvt1; Ypred(1)];
    YAo2 = [YAo2; Ytl(2)]; Ypvt2 = [Ypvt2; Ypred(2)];
    YAo3 = [YAo3; Ytl(3)]; Ypvt3 = [Ypvt3; Ypred(3)];
end
MRE_Group = mean(mre); MAE_Group = mean(mae);
MSE_Group = mse(YTest, labelsTest, DataFormat="BC");

if pltReg
    BT1 = MLR2([YAo1, Ypvt1], 0); if BT1(1)>1, BT1(1)=1/BT1(1); end
    BT2 = MLR2([YAo2, Ypvt2], 0); if BT2(1)>1, BT2(1)=1/BT2(1); end
    BT3 = MLR2([YAo3, Ypvt3], 0); if BT3(1)>1, BT3(1)=1/BT3(1); end
    pastel_gray = [0.663 0.663 0.663]; pastel_green = [0.537 0.812 0.941]; pastel_orange = [0.992 0.761 0.506];
    figure(9);
    subplot(1,3,1); plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray,'LineWidth',2); hold on; plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange,'LineWidth',2); plot([0;YAo1],BT1(1)*[0;YAo1],'-','Color',pastel_green,'LineWidth',2); grid on; title('Corners');
    subplot(1,3,2); plot([0;YAo2],[0;Ypvt2],'o','Color',pastel_gray,'LineWidth',2); hold on; plot([0;YAo2],[0;YAo2],'-','Color',pastel_orange,'LineWidth',2); plot([0;YAo2],BT2(1)*[0;YAo2],'-','Color',pastel_green,'LineWidth',2); grid on; title('Top-Bottom');
    subplot(1,3,3); plot([0;YAo3],[0;Ypvt3],'o','Color',pastel_gray,'LineWidth',2); hold on; plot([0;YAo3],[0;YAo3],'-','Color',pastel_orange,'LineWidth',2); plot([0;YAo3],BT3(1)*[0;YAo3],'-','Color',pastel_green,'LineWidth',2); grid on; title('Left-Right');
end

%% Metrics - TB / LR (half corners)
mre = []; mae = []; mse_vals = [];
for i = 1:ntest
    i1 = (i-1)*3+1; i2 = i*3;
    Ytl = labelsTest(i1:i2,1)'; Ypred = YTest(i1:i2,1)';
    Aopt1 = 0.5*Ytl(1) + Ytl(2); Apred1 = 0.5*Ypred(1) + Ypred(2);
    Aopt2 = 0.5*Ytl(1) + Ytl(3); Apred2 = 0.5*Ypred(1) + Ypred(3);
    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    [MRE2, MAE2] = computeErrors(Aopt2, Apred2);
    mre = [mre; MRE1; MRE2]; mae = [mae; MAE1; MAE2];
    mse_vals = [mse_vals; (Aopt1-Apred1)^2; (Aopt2-Apred2)^2];
end
MRE_TBLR = mean(mre); MAE_TBLR = mean(mae); MSE_TBLR = mean(mse_vals);

%% Metrics - Whole section
mre = []; mae = []; mse_vals = [];
for i = 1:ntest
    i1 = (i-1)*numNodesGNN+1; i2 = i*numNodesGNN;
    Ytl = labelsTest(i1:i2,1)'; Ypred = YTest(i1:i2,1)';
    Aopt = sum(Ytl); Apred = sum(Ypred);
    [MRE1, MAE1] = computeErrors(Aopt, Apred);
    mre = [mre; MRE1]; mae = [mae; MAE1]; mse_vals = [mse_vals; (Aopt-Apred)^2];
end
MRE_Total = mean(mre); MAE_Total = mean(mae); MSE_Total = mean(mse_vals);

mse3cases = extractdata([MSE_Total; MSE_TBLR; MSE_Group]);
mre3cases = [MRE_Total; MRE_TBLR; MRE_Group];
mae3cases = [MAE_Total; MAE_TBLR; MAE_Group];
end

%% Local functions
function Y = model1GCN1FC(parameters, X, A)
    ANorm = normalizeAdjacency(A);
    Z1 = relu(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = relu(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Z3 = elu(single(full(ANorm)) * Z2 * double(parameters.mult1.Weights));
    Z4 = relu(Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b);
    Y = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

function [loss, gradients] = modelLoss1Fc1Conv1Fc(parameters, X, A, T)
    Y = model1GCN1FC(parameters, X, A);
    loss = mse(Y, T, DataFormat="BC");
    gradients = dlgradient(loss, parameters);
end

function ANorm = normalizeAdjacency(A)
    A = A + speye(size(A));
    degree = sum(A, 2);
    degreeInvSqrt = sparse(sqrt(1./degree));
    ANorm = diag(degreeInvSqrt) * A * diag(degreeInvSqrt);
end

function weights = initializeGlorot(sz, numOut, numIn, className)
    if nargin < 4, className = 'single'; end
    Z = 2*rand(sz, className) - 1;
    bound = sqrt(6 / (numIn + numOut));
    weights = dlarray(bound * Z);
end

function parameter = initializeZeros(sz, className)
    if nargin < 2, className = 'single'; end
    parameter = dlarray(zeros(sz, className));
end

function varargout = trainingPartitions(numObservations, splits)
    numPartitions = numel(splits);
    varargout = cell(1, numPartitions);
    idx = randperm(numObservations);
    idxEnd = 0;
    for i = 1:numPartitions-1
        idxStart = idxEnd + 1;
        idxEnd = idxStart + floor(splits(i)*numObservations) - 1;
        varargout{i} = idx(idxStart:idxEnd);
    end
    varargout{end} = idx(idxEnd+1:end);
end

function [ATrain,AValidation,ATest,adjacencyDataTrain,adjacencyDataValidation,...
    adjacencyDataTest,XTrain,XValidation,XTest,labelsTrain,labelsValidation,...
    labelsTest,muX,sigsqX] = dataPlainGNN(features1,features2,features3,YN1,YN2,YN3,adjacency,numNodesGNN)
    [numObservations, numFeatures] = size(features1);
    adjacency = repmat(adjacency, [1 1 numObservations]);
    DataX = zeros(numNodesGNN, numFeatures, numObservations);
    for i = 1:numObservations
        DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
    end
    nodesAb1to3 = [YN1, YN2, YN3];
    [idxTrain, idxValidation, idxTest] = trainingPartitions(numObservations, [0.7 0.15 0.15]);
    adjacencyDataTrain = adjacency(:,:,idxTrain);
    adjacencyDataValidation = adjacency(:,:,idxValidation);
    adjacencyDataTest = adjacency(:,:,idxTest);
    DataXTrain = DataX(:,:,idxTrain); DataXValidation = DataX(:,:,idxValidation); DataXTest = DataX(:,:,idxTest);
    AsDataTrain = nodesAb1to3(idxTrain,:); AsDataValidation = nodesAb1to3(idxValidation,:); AsDataTest = nodesAb1to3(idxTest,:);
    [ATrain, XTrain, labelsTrain] = preprocessData(adjacencyDataTrain, DataXTrain, AsDataTrain);
    [AValidation, XValidation, labelsValidation] = preprocessData(adjacencyDataValidation, DataXValidation, AsDataValidation);
    [ATest, XTest, labelsTest] = preprocessData(adjacencyDataTest, DataXTest, AsDataTest);
    muX = mean(XTrain); sigsqX = var(XTrain, 1);
    XTrain = (XTrain - muX)./sqrt(sigsqX);
    XValidation = (XValidation - muX)./sqrt(sigsqX);
    XTest = dlarray((XTest - muX)./sqrt(sigsqX));
end

function [adjacency, features, labels] = preprocessData(adjacencyData, XData, YData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
    labels = [];
    for i = 1:size(adjacencyData, 3)
        labels = [labels; YData(i, :)'];
    end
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

function [mre, mae] = computeErrors(Aopt, Apred)
    mae = abs(Aopt - Apred);
    if Aopt > 0
        mre = mae / Aopt;
    else
        mre = double(Apred > 0);
    end
    if isdlarray(mre), mre = extractdata(mre); end
    if isdlarray(mae), mae = extractdata(mae); end
end

function B = MLR2(D, inter)
    n = size(D, 1); p = size(D, 2);
    if inter == 1, X = [ones(n,1), D(:,1:p-1)]; else, X = D(:,1:p-1); end
    Y = D(:, p);
    B = (X'*X) \ (X'*Y);
end
