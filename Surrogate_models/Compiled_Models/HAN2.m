

clear all
clc
%% HAN with XGBoost class routing (As from pretrained GAT)
% Targets use standard normalization. Pretrained GAT is used only for XGBoost's As feature.

doTraining = true;

%% Load data

DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
EXCEL_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');
SHEET = 'N_3000';          % change as needed (N_1000, N_5000, ...)

DIR_TO_SAVE_HAN = 'HAN2';
if ~exist(DIR_TO_SAVE_HAN, 'dir')
    mkdir(DIR_TO_SAVE_HAN);
end
nameModelHAN = ['HAN_As_3DSym_' SHEET];
nameNheadsHAN = ['nHeads_HAN_As_3DSym_' SHEET];
nameScalers = ['scalers_HAN_As_3DSym_' SHEET];

DIR_XGBOOST = 'XGBoost_As';
nameClassMdl = fullfile(DIR_XGBOOST, ['xgboost_model_' SHEET '_As.json']);
nameScalerXG = fullfile(DIR_XGBOOST, ['scaler_' SHEET '_As.pkl']);

% Check XGBoost files exist
if ~exist(nameClassMdl, 'file') || ~exist(nameScalerXG, 'file')
    error('XGBoost model or scaler not found for sheet %s in folder %s. Expected:\n  %s\n  %s', ...
          SHEET, DIR_XGBOOST, nameClassMdl, nameScalerXG);
end

% Load XGBoost scaler (sklearn StandardScaler via joblib)
try
    scalerXG = py.joblib.load(nameScalerXG);
    muX_CAXG = double(scalerXG.mean_);
    % Prefer variance; fall back to scale_^2
    try
        sigsqX_CAXG = double(scalerXG.var_);
    catch
        sigsqX_CAXG = double(scalerXG.scale_).^2;
    end
catch ME
    error('Failed to load XGBoost scaler %s: %s', nameScalerXG, ME.message);
end

% Read the specific sheet
T = readtable(EXCEL_FILE, 'Sheet', SHEET);

% Convert to numeric matrix (skip header row automatically)
DR1 = table2array(T);

% Optional: if some columns are non-numeric, use:
% DR1 = table2array(T(:, vartype('numeric')));

n = size(DR1, 1);
subsize = n;

idxSubData = ceil(rand(subsize, 1) * n);
DR = DR1(idxSubData, :);

n = size(DR, 1);

% Define raw features for pretrained GAT call (whose outputs are used for xgboost)
X = DR(:, 1:9);
%% Total rebar area from pretrained GAT (only for XGBoost)
AsoPlainGNN = extractdata(predictAso(X, 10, SHEET));

%% XGBoost class prediction (includes As from pretrained GAT)
[~, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsoPlainGNN, muX_CAXG, sigsqX_CAXG, nameClassMdl);


%% Preprocess (standard target normalization)
nSubBatches = 4;
[dsTrain, muY, sigsqY, XTest, TValidation, XValidation, ...
 labelsTest, AValidation, ATest, classTest, classValidation, adjacencyDataTrain, ...
 muX, sigsqX] = preprocessAllDataStd(DR, classRDP, nSubBatches);

if doTraining
    %% Initialize parameters
    parameters = struct;
    numHidden = 32;
    numInputFeatures = size(XTest, 2);
    hidden_sem = 32;

    for k = 1:3
        sz = [numInputFeatures numHidden];
        parameters.(['Embedding' num2str(k)]).Weights = initializeGlorot(sz, numHidden, numInputFeatures, "double");
        parameters.(['Embedding' num2str(k)]).b = initializeZeros([1, numHidden]);
    end

    numHeads = struct;
    numHeads.attn1 = 4; numHeads.attn2 = 4; numHeads.attn3 = 4;
    for k = 1:3
        sz = [numHidden numHidden];
        parameters.(['attn' num2str(k)]).Weights.linearWeights = initializeGlorot(sz, numHidden, numHidden, 'double');
        parameters.(['attn' num2str(k)]).Weights.attentionWeights = initializeGlorot([numHidden 2], 1, 2*numHidden, 'double');
    end

    for k = 1:3
        parameters.SemanticAttention.WeightsClass{k} = initializeGlorot([numHidden, hidden_sem], hidden_sem, numHidden, "double");
    end
    parameters.SemanticAttention.SemanticQuery = initializeGlorot([hidden_sem, 1], 1, hidden_sem, "double");

    sz = [hidden_sem numHidden];
    parameters.Decoder1.Weights = initializeGlorot(sz, numHidden, hidden_sem, "double");
    parameters.Decoder1.b = initializeZeros([1, numHidden]);

    sz = [numHidden 1];
    parameters.Decoder2.Weights = initializeGlorot(sz, 1, numHidden, "double");
    parameters.Decoder2.b = initializeZeros([1, 1]);

    %% Training
    averageGrad = []; averageSqGrad = [];
    monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], Info="Epoch", XLabel="Iteration");
    groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);

    nbatches = nSubBatches;
    numEpochs = floor(600 / nbatches);
    initialLearnRate = 0.01;
    learnRateDecay = 0.001;

    epoch = 0; iteration = 0; learningRate = initialLearnRate;

    while epoch < numEpochs && ~monitor.Stop
        epoch = epoch + 1;
        idx = randperm(nbatches);
        dsTrain = dsTrain(idx, :);

        for j = 1:nbatches
            iteration = iteration + 1;
            TTrain = dsTrain{j, 2};
            XTrain = dsTrain{j, 3};
            cTrain = dsTrain{j, 4};

            ATrain = sparse([]);
            nnodes = size(XTrain, 1);
            ngraphs = nnodes / 3;
            for iB = 1:ngraphs
                A = adjacencyDataTrain(:, :, iB);
                ATrain = blkdiag(ATrain, A);
            end

            [loss, gradients] = dlfeval(@modelLossHAN, parameters, ATrain, TTrain, XTrain, numHeads, cTrain);

            [parameters, averageGrad, averageSqGrad] = ...
                adamupdate(parameters, gradients, averageGrad, averageSqGrad, iteration, learningRate);

            recordMetrics(monitor, iteration, TrainingLoss=loss);
            updateInfo(monitor, Epoch=epoch + " of " + numEpochs);

            if mod(iteration, 10) == 0 || iteration == 1
                if ~isempty(XValidation)
                    YVal = modelHAN(parameters, XValidation, AValidation, numHeads, false, classValidation);
                    valLoss = mse(YVal, TValidation, DataFormat="BC");
                    recordMetrics(monitor, iteration, ValidationLoss=valLoss);
                end
            end

            learningRate = initialLearnRate / (1 + learnRateDecay * iteration / nbatches);
            monitor.Progress = 100 * epoch / numEpochs;
        end
    end

    % Save HAN model, heads and scalers
    save(fullfile(DIR_TO_SAVE_HAN, nameModelHAN), 'parameters');
    save(fullfile(DIR_TO_SAVE_HAN, nameNheadsHAN), 'numHeads');
    save(fullfile(DIR_TO_SAVE_HAN, nameScalers), 'muY', 'sigsqY', 'muX', 'sigsqX');

else
    % Load pretrained HAN
    loadedModel = load(fullfile(DIR_TO_SAVE_HAN, [nameModelHAN '.mat']));
    parameters = loadedModel.parameters;
    loadedHeads = load(fullfile(DIR_TO_SAVE_HAN, [nameNheadsHAN '.mat']));
    numHeads = loadedHeads.numHeads;
    load(fullfile(DIR_TO_SAVE_HAN, [nameScalers '.mat']));  % muY, sigsqY, muX, sigsqX
end

%% Evaluation
YTest = modelHAN(parameters, XTest, ATest, numHeads, false, classTest);

% Force column vectors
muY = muY(:);          % 3x1
sigsqY = sigsqY(:);    % 3x1

YTest_num = extractdata(YTest);
labelsTest_num = labelsTest;   % already numeric

nTest = length(YTest_num) / 3;
YTest_orig = zeros(size(YTest_num));
labelsTest_orig = zeros(size(labelsTest_num));

for i = 1:nTest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    % Denormalize the 3 node outputs of this graph
    YTest_orig(i1:i2) = YTest_num(i1:i2) .* sqrt(sigsqY) + muY;
    labelsTest_orig(i1:i2) = labelsTest_num(i1:i2) .* sqrt(sigsqY) + muY;
end

ntest = nTest;   % for the metrics sections below

%% ========== 1. Per-group metrics (corners / top-bottom / left-right) ==========
mre = []; mae = [];
YAo1 = []; Ypvt1 = [];
YAo2 = []; Ypvt2 = [];
YAo3 = []; Ypvt3 = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    Ytl = labelsTest_orig(i1:i2, 1)';
    Ypred = YTest_orig(i1:i2, 1)';
    
    [MRE1, MAE1] = computeErrors(Ytl(1), Ypred(1));
    [MRE2, MAE2] = computeErrors(Ytl(2), Ypred(2));
    [MRE3, MAE3] = computeErrors(Ytl(3), Ypred(3));
    
    mre = [mre; MRE1; MRE2; MRE3];
    mae = [mae; MAE1; MAE2; MAE3];
    
    YAo1 = [YAo1; Ytl(1)]; Ypvt1 = [Ypvt1; Ypred(1)];
    YAo2 = [YAo2; Ytl(2)]; Ypvt2 = [Ypvt2; Ypred(2)];
    YAo3 = [YAo3; Ytl(3)]; Ypvt3 = [Ypvt3; Ypred(3)];
end

disp('=== Per-group metrics ===');
disp('MRE (per group)');
disp(mean(mre));
disp('MAE (per group, mm^2)');
disp(mean(mae));

BT1 = MLR2([YAo1, Ypvt1], 0); if BT1(1) > 1, BT1(1) = 1/BT1(1); end
BT2 = MLR2([YAo2, Ypvt2], 0); if BT2(1) > 1, BT2(1) = 1/BT2(1); end
BT3 = MLR2([YAo3, Ypvt3], 0); if BT3(1) > 1, BT3(1) = 1/BT3(1); end

disp('R coefficient - Corners');       disp(BT1(1));
disp('R coefficient - Top-bottom');    disp(BT2(1));
disp('R coefficient - Left-right');    disp(BT3(1));

%% ========== 2. Top-Bottom / Left-Right combined metrics ==========
mre_tb_lr = []; mae_tb_lr = [];
YAo_tb = []; Ypvt_tb = [];
YAo_lr = []; Ypvt_lr = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    Ytl = labelsTest_orig(i1:i2, 1)';
    Ypred = YTest_orig(i1:i2, 1)';
    
    % Top-bottom = 0.5*corners + top-bottom
    Aopt_tb = 0.5*Ytl(1) + Ytl(2);
    Apred_tb = 0.5*Ypred(1) + Ypred(2);
    
    % Left-right = 0.5*corners + left-right
    Aopt_lr = 0.5*Ytl(1) + Ytl(3);
    Apred_lr = 0.5*Ypred(1) + Ypred(3);
    
    [MRE_tb, MAE_tb] = computeErrors(Aopt_tb, Apred_tb);
    [MRE_lr, MAE_lr] = computeErrors(Aopt_lr, Apred_lr);
    
    mre_tb_lr = [mre_tb_lr; MRE_tb; MRE_lr];
    mae_tb_lr = [mae_tb_lr; MAE_tb; MAE_lr];
    
    YAo_tb  = [YAo_tb;  Aopt_tb];  Ypvt_tb  = [Ypvt_tb;  Apred_tb];
    YAo_lr  = [YAo_lr;  Aopt_lr];  Ypvt_lr  = [Ypvt_lr;  Apred_lr];
end

disp(' ');
disp('=== Top-Bottom / Left-Right metrics ===');
disp('MRE');
disp(mean(mre_tb_lr));
disp('MAE (mm^2)');
disp(mean(mae_tb_lr));

BT_tb = MLR2([YAo_tb, Ypvt_tb], 0); if BT_tb(1) > 1, BT_tb(1) = 1/BT_tb(1); end
BT_lr = MLR2([YAo_lr, Ypvt_lr], 0); if BT_lr(1) > 1, BT_lr(1) = 1/BT_lr(1); end

disp('R coefficient - Top/Bottom');  disp(BT_tb(1));
disp('R coefficient - Left/Right');  disp(BT_lr(1));

%% ========== 3. Whole-section metrics ==========
mre_sec = []; mae_sec = [];
YAo_sec = []; Ypvt_sec = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Aopt = sum(labelsTest_orig(i1:i2));
    Apred = sum(YTest_orig(i1:i2));
    
    [MRE1, MAE1] = computeErrors(Aopt, Apred);
    mre_sec = [mre_sec; MRE1];
    mae_sec = [mae_sec; MAE1];
    
    YAo_sec  = [YAo_sec;  Aopt];
    Ypvt_sec = [Ypvt_sec; Apred];
end

BT_sec = MLR2([YAo_sec, Ypvt_sec], 0);
if BT_sec(1) > 1, BT_sec(1) = 1/BT_sec(1); end

disp(' ');
disp('=== Whole-section metrics ===');
disp('MRE (whole section)');
disp(mean(mre_sec));
disp('MAE (whole section, mm^2)');
disp(mean(mae_sec));
disp('R coefficient - Whole section');
disp(BT_sec(1));

% MSE on real areas
mse_real = mean((YTest_orig - labelsTest_orig).^2);
disp('MSE (real areas)');
disp(mse_real);

%% ========== Regression plots ==========
pastel_gray   = [0.663, 0.663, 0.663];
pastel_green  = [0.537, 0.812, 0.941];
pastel_orange = [0.992, 0.761, 0.506];

% Figure 9 – Per-group (corners / top-bottom / left-right)
figure(9)
subplot(1,3,1)
plot([0; YAo1], [0; Ypvt1], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo1], [0; YAo1], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo1], BT1(1)*[0; YAo1], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT1(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Corners'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

subplot(1,3,2)
plot([0; YAo2], [0; Ypvt2], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo2], [0; YAo2], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo2], BT2(1)*[0; YAo2], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT2(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

subplot(1,3,3)
plot([0; YAo3], [0; Ypvt3], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo3], [0; YAo3], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo3], BT3(1)*[0; YAo3], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT3(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Left - right'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)
axis([0 5100 0 6000])

% Figure 13 – Top-Bottom / Left-Right combined
figure(13)
subplot(1,2,1)
plot([0; YAo_tb], [0; Ypvt_tb], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo_tb], [0; YAo_tb], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo_tb], BT_tb(1)*[0; YAo_tb], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT_tb(1))), 'Y=T', 'Fit')
xlabel('$Y$ (mm$^2$)', 'interpreter', 'latex')
ylabel('$\hat{Y}$ (mm$^2$)', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

subplot(1,2,2)
plot([0; YAo_lr], [0; Ypvt_lr], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo_lr], [0; YAo_lr], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo_lr], BT_lr(1)*[0; YAo_lr], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT_lr(1))), 'Y=T', 'Fit')
xlabel('$Y$ (mm$^2$)', 'interpreter', 'latex')
ylabel('$\hat{Y}$ (mm$^2$)', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Left - Right'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)
axis([0 5100 0 6000])

% Figure 11 – Whole section
figure(11)
plot([0; YAo_sec], [0; Ypvt_sec], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo_sec], [0; YAo_sec], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo_sec], BT_sec(1)*[0; YAo_sec], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT_sec(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs HAN solution:', 'Optimum rebar area of a Column', 'Whole section'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

%% ========== Required functions (no duplicates) ==========

function Y = modelHAN(parameters, X, A, numHeads, training, classRDP)
    % Soft routing: always compute all three branches
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1);
    [Z21,~] = graphAttention(Z1,A,parameters.attn1.Weights,numHeads.attn1,"cat");
    Z21  = elu(Z21) + Z1;

    Z1 = X * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z1 = elu(Z1);
    [Z22,~] = graphAttention(Z1,A,parameters.attn2.Weights,numHeads.attn2,"cat");
    Z22  = elu(Z22) + Z1;

    Z1 = X * parameters.Embedding3.Weights + parameters.Embedding3.b;
    Z1 = elu(Z1);
    [Z23,~] = graphAttention(Z1,A,parameters.attn3.Weights,numHeads.attn3,"cat");
    Z23  = elu(Z23) + Z1;

    % Semantic attention with soft bias
    [Z2, semantic_weights] = semanticAttentionHAN([Z21, Z22, Z23], ...
        parameters.SemanticAttention, classRDP);
    Z2 = elu(Z2);

    % Decoder layer 1
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z3);

    % Decoder layer 2
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = elu(Z5);
end

function [loss, gradients] = modelLossHAN(parameters, A, T, X, numHeads, classRDP)
    Y = modelHAN(parameters, X, A, numHeads, true, classRDP);
    loss = mse(Y, T, 'DataFormat', 'BC');
    gradients = dlgradient(dlarray(loss), parameters);
end

function [aggregated_features, attention_weights] = semanticAttentionHAN(class_features, params, classRDP)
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
    % Soft bias toward the predicted class
    bias_strength = 1.5;
    nGraphs = N/3;
    for g = 1:nGraphs
        nodeIdx = (g-1)*3 + (1:3);
        c = classRDP;
        if isvector(classRDP) && length(classRDP) >= g
            c = classRDP(g);
        end
        scores(nodeIdx, c) = scores(nodeIdx, c) + bias_strength;
    end
    attention_weights = softmax(scores, DataFormat="BC");
    weights_exp = reshape(attention_weights, N, 3, 1);
    aggregated_features = sum(class_3d .* weights_exp, 2);
    aggregated_features = reshape(aggregated_features, N, D);
    
end

function [nodeSignals, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsGNN, muX, sigsqX, modelPath)
    numObservations = size(X,1);
    b = X(:,1); h = X(:,2); fcu1 = X(:,3); pu1 = X(:,5);
    ex1 = X(:,6); ey1 = X(:,7); mux1 = X(:,8); muy1 = X(:,9);
    
    bhratio = b./h;
    b60 = 60./b;
    h60 = 60./h;
    punorm = pu1 ./ (b .* h .* fcu1);
    mux_norm = mux1 ./ (b.* h.^2 .* fcu1);
    muy_norm = muy1 ./ (h.* b.^2 .* fcu1);
    ex1_h = ex1./h;
    ey1_b = ey1./b;
    
    As = zeros(numObservations,1);
    for i = 1:numObservations
        idx = (i-1)*3+1:i*3;
        As(i,1) = sum(AsGNN(idx,1));
    end
    
    features = [b, h, ex1, ey1, As, bhratio, b60, h60, punorm, mux_norm, muy_norm, ex1_h, ey1_b];
    features = (features - muX) ./ sqrt(sigsqX);
    
    classRDP = predict_xgboost_python(modelPath, features)';
    
    nodeSignals = zeros(numObservations, 3);
    for i = 1:numObservations
        if classRDP(i) == 1
            nodeSignals(i,:) = [1, 1, 0];
        elseif classRDP(i) == 2
            nodeSignals(i,:) = [1, 0, 1];
        elseif classRDP(i) == 3
            nodeSignals(i,:) = [1, 1, 1];
        end
    end
    nodeSignals = dlarray(nodeSignals);
end

function classRDP = predict_xgboost_python(modelPath, features)
    py.importlib.import_module('xgboost');
    pyFeatures = py.numpy.array(features);
    xgb_model = py.xgboost.XGBClassifier();
    xgb_model.load_model(modelPath);
    pyPred = xgb_model.predict(pyFeatures);
    classRDP = double(pyPred.tolist()) + 1;
end

function [dsTrain, muY, sigsqY, XTest, TValidation, XValidation, ...
          labelsTest, AValidation, ATest, classTest, classValidation, adjacencyDataTrain, ...
          muX, sigsqX] = preprocessAllDataStd(DR, classRDP, nbatches)
    
    X = DR(:, 1:9);
    n = size(DR, 1);
    
    Yraw = [];
    Xe = [];
    classes = [];
    for j = 1:n
        t1 = DR(j,10)*DR(j,13)^2*pi/4;
        t2 = 2*DR(j,11)*DR(j,14)^2*pi/4;
        t3 = 2*DR(j,12)*DR(j,15)^2*pi/4;
        if (t1+t2+t3) > 0
            Yraw = [Yraw; t1, t2, t3];
            Xe = [Xe; X(j,:)];
            classes = [classes; classRDP(j)];
        end
    end
    n = size(Xe, 1);
    
    [idxTrain, idxVal, idxTest] = trainingPartitions(n, [0.7 0.15 0.15]);
    
    muY = mean(Yraw(idxTrain, :), 1);
    sigsqY = var(Yraw(idxTrain, :), 0, 1);
    Ynorm = (Yraw - muY) ./ sqrt(sigsqY);
    
    Cc = 50;
    b = Xe(:,1); h = Xe(:,2);
    ex = Xe(:,6); ey = Xe(:,7); Mx = Xe(:,8); My = Xe(:,9);
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
    Mxh = Mx./(h-Cc); Myb = My./(b-Cc); MxbMyh = 0.5*(Mxh+Myb);
    
    f1 = [MxbMyh, Xe(:,4:5), exy, Mxy];
    f2 = [Mxh,    Xe(:,4:5), ex,  Mx];
    f3 = [Myb,    Xe(:,4:5), ey,  My];
    
    DataX = zeros(3, size(f1,2), n);
    for i = 1:n
        DataX(:,:,i) = [f1(i,:); f2(i,:); f3(i,:)];
    end
    
    adjacency = ones(3);
    adjacency = repmat(adjacency, [1 1 n]);
    
    [~, XTrain, labelsTrain] = preprocessData(adjacency(:,:,idxTrain), DataX(:,:,idxTrain), Ynorm(idxTrain,:));
    [AValidation, XValidation, labelsValidation] = preprocessData(adjacency(:,:,idxVal), DataX(:,:,idxVal), Ynorm(idxVal,:));
    [ATest, XTest, labelsTest] = preprocessData(adjacency(:,:,idxTest), DataX(:,:,idxTest), Ynorm(idxTest,:));
    
    muX = mean(XTrain); sigsqX = var(XTrain, 1);
    XTrain = (XTrain - muX)./sqrt(sigsqX);
    XValidation = (XValidation - muX)./sqrt(sigsqX);
    XTest = (XTest - muX)./sqrt(sigsqX);
    
    XTest = dlarray(XTest);
    XValidation = dlarray(XValidation);
    TValidation = labelsValidation;
    classTest = classes(idxTest);
    classValidation = classes(idxVal);
    
    adjacencyDataTrain = adjacency(:,:,idxTrain);
    
    ngraphsTrain = size(XTrain,1)/3;
    ngraphsBatch = fix(ngraphsTrain / nbatches);
    nnodesBatch = ngraphsBatch * 3;
    
    dsTrain = cell(nbatches, 4);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatch + 1;
        i2 = i*nnodesBatch;
        g1 = (i-1)*ngraphsBatch + 1;
        g2 = i*ngraphsBatch;
        dsTrain{i,1} = [];
        dsTrain{i,2} = labelsTrain(i1:i2,:);
        dsTrain{i,3} = dlarray(XTrain(i1:i2,:));
        dsTrain{i,4} = classes(idxTrain(g1:g2));
    end
end

function Z = dropout(X, Probability, training)
    if training
        dropoutMask = (rand(size(X), 'like', X) > Probability);
        scale = 1 / (1 - Probability);
        Z = X * scale .* dropoutMask;
    else
        Z = X;
    end
end

function y = elu(x)
    y = max(0, x) + (exp(min(0, x)) - 1);
end

function [outputFeatures, normAttentionCoeff] = graphAttention(inputFeatures, adjacency, weights, numHeads, aggregation)
    szFeatureMaps = size(weights.linearWeights);
    numOutputFeatureMapsPerHead = szFeatureMaps(2)/numHeads;
    linearWeights = reshape(weights.linearWeights, [szFeatureMaps(1), numOutputFeatureMapsPerHead, numHeads]);
    attentionWeights = reshape(weights.attentionWeights, [numOutputFeatureMapsPerHead, 2, numHeads]);

    value = pagemtimes(inputFeatures, linearWeights);

    query = pagemtimes(value, attentionWeights(:, 1, :));
    key = pagemtimes(value, attentionWeights(:, 2, :));

    attentionCoefficients = query + permute(key, [2, 1, 3]);
    attentionCoefficients = leakyrelu(attentionCoefficients, 0.2);

    mask = -10e9 * (1 - adjacency);
    attentionCoefficients = attentionCoefficients + mask;

    normAttentionCoeff = softmax(attentionCoefficients, DataFormat="BCU");
    headOutputFeatures = pagemtimes(normAttentionCoeff, value);

    if strcmp(aggregation, "cat")
        outputFeatures = headOutputFeatures(:, :);
    else
        outputFeatures = mean(headOutputFeatures, 3);
    end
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

function [adjacency, features, labels] = preprocessData(adjacencyData, XData, YData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
    labels = [];
    for i = 1:size(adjacencyData, 3)
        labels = [labels; YData(i, :)'];
    end
end

function [adjacency, features] = preprocessPredictors(adjacencyData, XData)
    adjacency = sparse([]);
    features = [];
    numNodes = size(XData, 1);
    numFeatures = size(XData, 2);
    for i = 1:size(adjacencyData, 3)
        A = adjacencyData(1:numNodes, 1:numNodes, i);
        X = XData(1:numNodes, 1:numFeatures, i);
        adjacency = blkdiag(adjacency, A);
        features = [features; X];
    end
end

function Aso3 = predictAso(X, nbatches, SHEET)
    Ccx = 50; Ccy = 50;
    b = X(:,1); h = X(:,2); fcu = X(:,3); poc = X(:,4);
    Pu = X(:,5); ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
    
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
    Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx);
    MxbMyh = 0.5*(Mxh+Myb);
    
    features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
    features2 = [Mxh,    fcu, poc, Pu, ex,  Mx];
    features3 = [Myb,    fcu, poc, Pu, ey,  My];
    
    elements = [1 2 3; 2 3 1];
    numNodesGNN = 3;
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements, 2)
        nodesForElement = elements(:, i);
        for node = nodesForElement
            adjacency(nodesForElement, node) = 1;
        end
    end
    
    % Load pretrained GAT model and scalers from GAT folder
    gatDir = 'GAT';
    nameGATAs = ['GAT_As_3DSym_' SHEET];
    nameGATNHeads = ['nHeads_GAT_As_3DSym_' SHEET];
    nameScalersGAT = ['scalers_GAT_As_3DSym_' SHEET];
    
    paramGAT = load(fullfile(gatDir, [nameGATAs '.mat']));
    numHeadsGAT = load(fullfile(gatDir, [nameGATNHeads '.mat']));
    scalersGAT = load(fullfile(gatDir, [nameScalersGAT '.mat']));
    
    muX = scalersGAT.muX;
    sigsqX = scalersGAT.sigsqX;
    muY1 = scalersGAT.muY1;
    sigsqY1 = scalersGAT.sigsqY1;
    muY2 = scalersGAT.muY2;
    sigsqY2 = scalersGAT.sigsqY2;
    muY3 = scalersGAT.muY3;
    sigsqY3 = scalersGAT.sigsqY3;
    
    [~, XTest] = dataPlainGNN(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX);
    
    n = size(X, 1);
    ngraphsBatch = fix(n / nbatches);
    nnodesBatch = ngraphsBatch * 3;
    Aso3 = dlarray([]);
    
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatch + 1;
        i2 = i*nnodesBatch;
        if i == nbatches
            ngraphsBatchFinal = n - (i-1)*ngraphsBatch;
            A = sparse([]);
            for j = 1:ngraphsBatchFinal
                A = blkdiag(A, adjacency);
            end
            ds = XTest(i1:end, :);
        else
            A = sparse([]);
            for j = 1:ngraphsBatch
                A = blkdiag(A, adjacency);
            end
            ds = XTest(i1:i2, :);
        end
        Aso3Batch = GNNAsModel2FC1GAT2FC(paramGAT.parameters, ds, A, numHeadsGAT.numHeads);
        Aso3 = cat(1, Aso3, Aso3Batch);
    end
    
    for i = 1:n
        i1 = (i-1)*3 + 1;
        Aso3(i1,1)   = Aso3(i1,1)   * sqrt(sigsqY1) + muY1;
        Aso3(i1+1,1) = Aso3(i1+1,1) * sqrt(sigsqY2) + muY2;
        Aso3(i1+2,1) = Aso3(i1+2,1) * sqrt(sigsqY3) + muY3;
    end
end

function Y = GNNAsModel2FC1GAT2FC(parameters, X, A, numHeads)
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1);
    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = elu(Z2);
    [Z3, ~] = graphAttention(Z2, A, parameters.attn1.Weights, numHeads.attn1, "cat");
    Z3 = relu(Z3);
    Z4 = Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = relu(Z4);
    Y = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
end

function [ATest, XTest] = dataPlainGNN(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX)
    numObservations = size(features1, 1);
    numFeatures = size(features1, 2);
    adjacency = repmat(adjacency, [1 1 numObservations]);
    DataX = zeros(numNodesGNN, numFeatures, numObservations);
    for i = 1:numObservations
        DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
    end
    idxTest = 1:numObservations;
    adjacencyDataTest = adjacency(:,:,idxTest);
    DataXTest = DataX(:,:,idxTest);
    [ATest, XTest] = preprocessDataAsPlainGNN(adjacencyDataTest, DataXTest);
    XTest = (XTest - muX) ./ sqrt(sigsqX);
    XTest = dlarray(XTest);
end

function [adjacency, features] = preprocessDataAsPlainGNN(adjacencyData, XData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
end


function [B]=MLR2(D,inter)

n=length(D(:,1));
p=length(D(1,:));
if inter==1
    X=[ones(n,1),D(:,1:p-1)];
elseif inter==0
    X=[D(:,1:p-1)];
end
Y=D(:,p);

B=inv(X'*X)*X'*Y;
end

function [mre, mae] = computeErrors(Aopt, Apred)
    % Compute relative and absolute errors with safe handling of zero targets
    mae = abs(Aopt - Apred);
    if Aopt > 0
        mre = mae / Aopt;
    else
        if Apred > 0
            mre = 1;
        else
            mre = 0;
        end
    end
    if isdlarray(mre)
        mre = extractdata(mre);
    end
    if isdlarray(mae)
        mae = extractdata(mae);
    end
end

