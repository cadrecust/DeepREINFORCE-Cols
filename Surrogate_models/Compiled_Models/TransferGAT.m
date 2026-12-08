
clear all
clc
%% Single GAT for fractional rebar distribution
% Calls a pretrained GAT only for absolute total-area scaling.
% Architecture matches the requested model1FC1GAT1FC (softmax output).

doTraining = true;

%% Load data

DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
EXCEL_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');
SHEET = 'N_3000';          % change as needed (N_1000, N_5000, ...)

DIR_TO_SAVE_SeqGAT = 'TransGAT';
if ~exist(DIR_TO_SAVE_SeqGAT, 'dir')
    mkdir(DIR_TO_SAVE_SeqGAT);
end
nameModelSeqGAT = ['TransGAT_As_3DSym_' SHEET];
nameNheadsSeqGAT = ['nHeads_TransGAT_As_3DSym_' SHEET];
nameScalers = ['scalers_TransGAT_As_3DSym_' SHEET];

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

% Define features for pretrained GAT call
X = DR(:, 1:9);

%% Total rebar area from pretrained GAT (loads from GAT folder)
AsoPlainGNN = extractdata(predictAso(X, 10, SHEET));

%% Preprocess all data (fractional targets, no class filtering)
nSubBatches = 2;

[dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
 labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
 muX, sigsqX] = preprocessAllData(DR, AsoPlainGNN, nSubBatches);

if doTraining
    %% Transfer learning: initialize SeqGAT from pretrained GAT weights
    gatDir = 'GAT';
    nameGATAs = ['GAT_As_3DSym_' SHEET];
    nameGATNHeads = ['nHeads_GAT_As_3DSym_' SHEET];
    nameScalersGAT = ['scalers_GAT_As_3DSym_' SHEET];
    
    gatFile = fullfile(gatDir, [nameGATAs '.mat']);
    headsFile = fullfile(gatDir, [nameGATNHeads '.mat']);
    scalersFile = fullfile(gatDir, [nameScalersGAT '.mat']);
    
    if ~exist(gatFile, 'file') || ~exist(headsFile, 'file') || ~exist(scalersFile, 'file')
        error('Pretrained GAT files not found for sheet %s. Expected:\n  %s\n  %s\n  %s', ...
              SHEET, gatFile, headsFile, scalersFile);
    end
    
    paramGAT = load(gatFile);
    numHeadsGAT = load(headsFile);
    scalersGAT = load(scalersFile);
    
    % Store pretrained scalers for denormalization inside the loss
    muY_pre = [scalersGAT.muY1, scalersGAT.muY2, scalersGAT.muY3];
    sigsqY_pre = [scalersGAT.sigsqY1, scalersGAT.sigsqY2, scalersGAT.sigsqY3];
    
    %% Initialize SeqGAT parameters from pretrained GAT (same architecture)
    % Pretrained GAT: Embedding1 → Embedding2 → attn1 → Decoder1 → Decoder2
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 64;          % match pretrained GAT
    numInputFeatures = size(XTestPIGNN, 2);
    
    % Embedding1 – explicit copy so pretrained weights stay frozen
    if isfield(paramGAT.parameters, 'Embedding1') && ...
       isequal(size(paramGAT.parameters.Embedding1.Weights), [numInputFeatures, numHiddenFeatureMaps1])
        parameters.Embedding1.Weights = dlarray(extractdata(paramGAT.parameters.Embedding1.Weights));
        parameters.Embedding1.b = dlarray(extractdata(paramGAT.parameters.Embedding1.b));
        fprintf('Transferred Embedding1 (frozen copy)\n');
    else
        sz = [numInputFeatures numHiddenFeatureMaps1];
        parameters.Embedding1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numInputFeatures, "double");
        parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);
        fprintf('Embedding1 size mismatch – random init\n');
    end
    
    % Embedding2
    if isfield(paramGAT.parameters, 'Embedding2') && ...
       isequal(size(paramGAT.parameters.Embedding2.Weights), [numHiddenFeatureMaps1, numHiddenFeatureMaps2])
        parameters.Embedding2.Weights = dlarray(extractdata(paramGAT.parameters.Embedding2.Weights));
        parameters.Embedding2.b = dlarray(extractdata(paramGAT.parameters.Embedding2.b));
        fprintf('Transferred Embedding2 (frozen copy)\n');
    else
        sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
        parameters.Embedding2.Weights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
        parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);
        fprintf('Embedding2 size mismatch – random init\n');
    end
    
    % Attention
    numHeads = struct;
    if isfield(numHeadsGAT, 'numHeads')
        numHeads.attn1 = numHeadsGAT.numHeads.attn1;
    else
        numHeads.attn1 = 4;
    end
    
    if isfield(paramGAT.parameters, 'attn1')
        parameters.attn1.Weights.linearWeights = dlarray(extractdata(paramGAT.parameters.attn1.Weights.linearWeights));
        parameters.attn1.Weights.attentionWeights = dlarray(extractdata(paramGAT.parameters.attn1.Weights.attentionWeights));
        fprintf('Transferred attn1 (frozen copy)\n');
    else
        sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
        parameters.attn1.Weights.linearWeights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps2, 'double');
        parameters.attn1.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2], 1, 2*numHiddenFeatureMaps2, 'double');
    end
    
    % Decoder1
    if isfield(paramGAT.parameters, 'Decoder1') && ...
       isequal(size(paramGAT.parameters.Decoder1.Weights), [numHiddenFeatureMaps2, numHiddenFeatureMaps1])
        parameters.Decoder1.Weights = dlarray(extractdata(paramGAT.parameters.Decoder1.Weights));
        parameters.Decoder1.b = dlarray(extractdata(paramGAT.parameters.Decoder1.b));
        fprintf('Transferred Decoder1 (frozen copy)\n');
    else
        sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
        parameters.Decoder1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numHiddenFeatureMaps2, "double");
        parameters.Decoder1.b = initializeZeros([1, numHiddenFeatureMaps1]);
    end
    
    % Decoder2
    if isfield(paramGAT.parameters, 'Decoder2') && ...
       isequal(size(paramGAT.parameters.Decoder2.Weights), [numHiddenFeatureMaps1, 1])
        parameters.Decoder2.Weights = dlarray(extractdata(paramGAT.parameters.Decoder2.Weights));
        parameters.Decoder2.b = dlarray(extractdata(paramGAT.parameters.Decoder2.b));
        fprintf('Transferred Decoder2 (frozen copy)\n');
    else
        sz = [numHiddenFeatureMaps1 1];
        parameters.Decoder2.Weights = initializeGlorot(sz, 1, numHiddenFeatureMaps1, "double");
        parameters.Decoder2.b = initializeZeros([1, 1]);
    end
    
    % Drop the loaded pretrained parameters so they cannot be modified
    clear paramGAT numHeadsGAT;

    %% Training setup
    averageGrad = [];
    averageSqGrad = [];

    monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                      Info="Epoch", XLabel="Iteration");
    groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);

    nbatches = nSubBatches;
    numEpochs = floor(100 / nbatches);
    initialLearnRate = 0.01;
    learnRateDecay = 0.001;

    lossHistory = [];
    lossValidationHistory = [];
    validationFrequency = 10;
    epoch = 0;
    iteration = 0;
    learningRate = initialLearnRate;
    itervalid = 0;

    %% Training loop
    while epoch < numEpochs && ~monitor.Stop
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
            
            lossHistory(iteration, 1) = loss;
            
            [parameters, averageGrad, averageSqGrad] = ...
                adamupdate(parameters, gradients, averageGrad, averageSqGrad, iteration, learningRate);
            
            recordMetrics(monitor, iteration, TrainingLoss=loss);
            updateInfo(monitor, Epoch=epoch + " of " + numEpochs);
            
            if iteration == 1 || mod(iteration, validationFrequency) == 0
                itervalid = itervalid + 1;
                if ~isempty(XValidationPIGNN) && ~isempty(AValidation) && ~isempty(TValidation)
                    YVal_raw = model1FC1GAT1FC_raw(parameters, XValidationPIGNN, AValidation, numHeads, false);
                    % Denorm + fractional for consistent validation loss
                    nVal = size(YVal_raw, 1) / 3;
                    YVal_frac = YVal_raw;
                    for ii = 1:nVal
                        ii1 = (ii-1)*3 + 1;
                        Yd1 = YVal_raw(ii1,1)*sqrt(sigsqY_pre(1))+muY_pre(1);
                        Yd2 = YVal_raw(ii1+1,1)*sqrt(sigsqY_pre(2))+muY_pre(2);
                        Yd3 = YVal_raw(ii1+2,1)*sqrt(sigsqY_pre(3))+muY_pre(3);
                        s = Yd1+Yd2+Yd3;
                        if s > 0
                            YVal_frac(ii1:ii1+2,1) = [Yd1;Yd2;Yd3]/s;
                        else
                            YVal_frac(ii1:ii1+2,1) = 1/3;
                        end
                    end
                    valLoss = mse(YVal_frac, TValidation, DataFormat="BC");
                    lossValidationHistory(itervalid, 1) = valLoss;
                    recordMetrics(monitor, iteration, ValidationLoss=valLoss);
                end
            end
            
            learningRate = initialLearnRate / (1 + learnRateDecay * iteration / nbatches);
            monitor.Progress = 100 * epoch / numEpochs;
        end
    end

    % Save SeqGAT model, heads and scalers
    save(fullfile(DIR_TO_SAVE_SeqGAT, nameModelSeqGAT), 'parameters');
    save(fullfile(DIR_TO_SAVE_SeqGAT, nameNheadsSeqGAT), 'numHeads');
    save(fullfile(DIR_TO_SAVE_SeqGAT, nameScalers), 'muY', 'sigsqY', 'muX', 'sigsqX');

else
    % Load pretrained SeqGAT
    loadedModel = load(fullfile(DIR_TO_SAVE_SeqGAT, [nameModelSeqGAT '.mat']));
    parameters = loadedModel.parameters;
    loadedHeads = load(fullfile(DIR_TO_SAVE_SeqGAT, [nameNheadsSeqGAT '.mat']));
    numHeads = loadedHeads.numHeads;
    load(fullfile(DIR_TO_SAVE_SeqGAT, [nameScalers '.mat']));  % muY, sigsqY, muX, sigsqX
    
    % Also need pretrained scalers for the denorm-then-fractional path
    gatDir = 'GAT';
    nameScalersGAT = ['scalers_GAT_As_3DSym_' SHEET];
    scalersGAT = load(fullfile(gatDir, [nameScalersGAT '.mat']));
    muY_pre = [scalersGAT.muY1, scalersGAT.muY2, scalersGAT.muY3];
    sigsqY_pre = [scalersGAT.sigsqY1, scalersGAT.sigsqY2, scalersGAT.sigsqY3];
end

%% Test / evaluation
% Raw outputs → denormalize with pretrained scalers → fractional → scale by total As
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
    if s > 0
        YTest_frac(i1:i1+2,1) = [Yd1;Yd2;Yd3]/s;
    else
        YTest_frac(i1:i1+2,1) = 1/3;
    end
end

% Scale fractions by pretrained-GAT total As (same as original SeqGAT)
YTest = YTest_frac;
for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    YTest(i1:i2, 1) = YTest_frac(i1:i2, 1) .* dataAsTest(i, 1);
    labelsTest(i1:i2, 1) = labelsTest(i1:i2, 1) .* AsLabelTest(i, 1);
end
%% Performance metrics (per group) + plots
mre = [];
wc = 0;
YAo1 = []; Ypvt1 = [];
YAo2 = []; Ypvt2 = [];
YAo3 = []; Ypvt3 = [];

% Extract numeric data once
YTest_num = extractdata(YTest);
labelsTest_num = labelsTest;   % already numeric after denormalization

for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    Ytl = labelsTest_num(i1:i2, 1)';
    Ypred = YTest_num(i1:i2, 1)';
    
    Aopt = Ytl;
    Apred = Ypred;
    
    MRE = zeros(1, 3);
    for k = 1:3
        if Aopt(k) > 0
            MRE(k) = abs(Aopt(k) - Apred(k)) / Aopt(k);
        else
            MRE(k) = double(Apred(k) > 0);
        end
        if MRE(k) < 0.15
            wc = wc + 1;
        end
    end
    mre = [mre; MRE'];
    
    YAo1 = [YAo1; Ytl(1)]; Ypvt1 = [Ypvt1; Ypred(1)];
    YAo2 = [YAo2; Ytl(2)]; Ypvt2 = [Ypvt2; Ypred(2)];
    YAo3 = [YAo3; Ytl(3)]; Ypvt3 = [Ypvt3; Ypred(3)];
end

disp('MRE (per group)');
disp(mean(mre));

disp('R coefficient - Corners');
BT1 = MLR2([YAo1, Ypvt1], 0); 
if BT1(1) > 1, BT1(1) = 1/BT1(1); end
disp(BT1(1));

disp('R coefficient - Top-bottom');
BT2 = MLR2([YAo2, Ypvt2], 0); 
if BT2(1) > 1, BT2(1) = 1/BT2(1); end
disp(BT2(1));

disp('R coefficient - Left-right');
BT3 = MLR2([YAo3, Ypvt3], 0); 
if BT3(1) > 1, BT3(1) = 1/BT3(1); end
disp(BT3(1));

disp('Accuracy (MRE < 0.15)');
disp(wc / (3*ntest));

% Whole-section MRE
mre_sec = zeros(ntest, 1);
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Aopt = sum(labelsTest_num(i1:i2));
    Apred = sum(YTest_num(i1:i2));
    if Aopt > 0
        mre_sec(i) = abs(Aopt - Apred) / Aopt;
    else
        mre_sec(i) = double(Apred > 0);
    end
end
disp('MRE (whole section)');
disp(mean(mre_sec));

%% Regression plots (same style as HANet)
% Define pastel colors
pastel_gray   = [0.663, 0.663, 0.663];
pastel_green  = [0.537, 0.812, 0.941];
pastel_orange = [0.992, 0.761, 0.506];

% Per-group plots (corners / top-bottom / left-right)
figure(9)
subplot(1,3,1)
plot([0; YAo1], [0; Ypvt1], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo1], [0; YAo1], '-', 'Color', pastel_orange, 'LineWidth', 2)
YPT1 = BT1(1) * [0; YAo1];
plot([0; YAo1], YPT1, '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT1(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Corners'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

subplot(1,3,2)
plot([0; YAo2], [0; Ypvt2], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo2], [0; YAo2], '-', 'Color', pastel_orange, 'LineWidth', 2)
YPT2 = BT2(1) * [0; YAo2];
plot([0; YAo2], YPT2, '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT2(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

subplot(1,3,3)
plot([0; YAo3], [0; Ypvt3], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo3], [0; YAo3], '-', 'Color', pastel_orange, 'LineWidth', 2)
YPT3 = BT3(1) * [0; YAo3];
plot([0; YAo3], YPT3, '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT3(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Left - right'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)
axis([0 5100 0 6000])

%% Performance metrics + regression plots
% Extract numeric data once
YTest_num = extractdata(YTest);
labelsTest_num = labelsTest;   % already numeric after denormalization

ntest = size(labelsTest_num, 1) / 3;

%% ========== 1. Per-group metrics (corners / top-bottom / left-right) ==========
mre = [];
wc = 0;
YAo1 = []; Ypvt1 = [];
YAo2 = []; Ypvt2 = [];
YAo3 = []; Ypvt3 = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    Ytl = labelsTest_num(i1:i2, 1)';
    Ypred = YTest_num(i1:i2, 1)';
    
    Aopt = Ytl;
    Apred = Ypred;
    
    MRE = zeros(1, 3);
    for k = 1:3
        if Aopt(k) > 0
            MRE(k) = abs(Aopt(k) - Apred(k)) / Aopt(k);
        else
            MRE(k) = double(Apred(k) > 0);
        end
        if MRE(k) < 0.15
            wc = wc + 1;
        end
    end
    mre = [mre; MRE'];
    
    YAo1 = [YAo1; Ytl(1)]; Ypvt1 = [Ypvt1; Ypred(1)];
    YAo2 = [YAo2; Ytl(2)]; Ypvt2 = [Ypvt2; Ypred(2)];
    YAo3 = [YAo3; Ytl(3)]; Ypvt3 = [Ypvt3; Ypred(3)];
end

disp('=== Per-group metrics ===');
disp('MRE (per group)');
disp(mean(mre));

BT1 = MLR2([YAo1, Ypvt1], 0); if BT1(1) > 1, BT1(1) = 1/BT1(1); end
BT2 = MLR2([YAo2, Ypvt2], 0); if BT2(1) > 1, BT2(1) = 1/BT2(1); end
BT3 = MLR2([YAo3, Ypvt3], 0); if BT3(1) > 1, BT3(1) = 1/BT3(1); end

disp('R coefficient - Corners');       disp(BT1(1));
disp('R coefficient - Top-bottom');    disp(BT2(1));
disp('R coefficient - Left-right');    disp(BT3(1));
disp('Accuracy (MRE < 0.15)');         disp(wc / (3*ntest));

%% ========== 2. Top-Bottom / Left-Right combined metrics ==========
mre_tb_lr = [];
wc_tb_lr = 0;
YAo_tb = []; Ypvt_tb = [];
YAo_lr = []; Ypvt_lr = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    
    Ytl = labelsTest_num(i1:i2, 1)';
    Ypred = YTest_num(i1:i2, 1)';
    
    % Top-bottom = 0.5*corners + top-bottom
    Aopt_tb = 0.5*Ytl(1) + Ytl(2);
    Apred_tb = 0.5*Ypred(1) + Ypred(2);
    
    % Left-right = 0.5*corners + left-right
    Aopt_lr = 0.5*Ytl(1) + Ytl(3);
    Apred_lr = 0.5*Ypred(1) + Ypred(3);
    
    MRE_tb = (Aopt_tb > 0) * abs(Aopt_tb - Apred_tb)/Aopt_tb + (Aopt_tb <= 0)*double(Apred_tb > 0);
    MRE_lr = (Aopt_lr > 0) * abs(Aopt_lr - Apred_lr)/Aopt_lr + (Aopt_lr <= 0)*double(Apred_lr > 0);
    
    mre_tb_lr = [mre_tb_lr; MRE_tb; MRE_lr];
    if MRE_tb < 0.15, wc_tb_lr = wc_tb_lr + 1; end
    if MRE_lr < 0.15, wc_tb_lr = wc_tb_lr + 1; end
    
    YAo_tb  = [YAo_tb;  Aopt_tb];  Ypvt_tb  = [Ypvt_tb;  Apred_tb];
    YAo_lr  = [YAo_lr;  Aopt_lr];  Ypvt_lr  = [Ypvt_lr;  Apred_lr];
end

disp(' ');
disp('=== Top-Bottom / Left-Right metrics ===');
disp('MRE');
disp(mean(mre_tb_lr));

BT_tb = MLR2([YAo_tb, Ypvt_tb], 0); if BT_tb(1) > 1, BT_tb(1) = 1/BT_tb(1); end
BT_lr = MLR2([YAo_lr, Ypvt_lr], 0); if BT_lr(1) > 1, BT_lr(1) = 1/BT_lr(1); end

disp('R coefficient - Top/Bottom');  disp(BT_tb(1));
disp('R coefficient - Left/Right');  disp(BT_lr(1));
disp('Accuracy (MRE < 0.15)');       disp(wc_tb_lr / (2*ntest));

%% ========== 3. Whole-section metrics ==========
mre_sec = zeros(ntest, 1);
YAo_sec = []; Ypvt_sec = [];

for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Aopt = sum(labelsTest_num(i1:i2));
    Apred = sum(YTest_num(i1:i2));
    if Aopt > 0
        mre_sec(i) = abs(Aopt - Apred) / Aopt;
    else
        mre_sec(i) = double(Apred > 0);
    end
    YAo_sec  = [YAo_sec;  Aopt];
    Ypvt_sec = [Ypvt_sec; Apred];
end

BT_sec = MLR2([YAo_sec, Ypvt_sec], 0);
if BT_sec(1) > 1, BT_sec(1) = 1/BT_sec(1); end

disp(' ');
disp('=== Whole-section metrics ===');
disp('MRE (whole section)');
disp(mean(mre_sec));
disp('R coefficient - Whole section');
disp(BT_sec(1));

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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Corners'}, 'interpreter', 'latex')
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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Left - right'}, 'interpreter', 'latex')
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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Left - Right'}, 'interpreter', 'latex')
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
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Whole section'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)

% Whole-section plot
YAo_sec = []; Ypvt_sec = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    YAo_sec  = [YAo_sec;  sum(labelsTest_num(i1:i2))];
    Ypvt_sec = [Ypvt_sec; sum(YTest_num(i1:i2))];
end
BT_sec = MLR2([YAo_sec, Ypvt_sec], 0);
if BT_sec(1) > 1, BT_sec(1) = 1/BT_sec(1); end

figure(11)
plot([0; YAo_sec], [0; Ypvt_sec], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo_sec], [0; YAo_sec], '-', 'Color', pastel_orange, 'LineWidth', 2)
YPT_sec = BT_sec(1) * [0; YAo_sec];
plot([0; YAo_sec], YPT_sec, '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT_sec(1))), 'Y=T', 'Fit')
xlabel('$Y$', 'interpreter', 'latex')
ylabel('$\hat{Y}$', 'interpreter', 'latex')
title({'True vs GAT solution:', 'Optimum rebar area of a Column', 'Whole section'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16)
%% ========== Supporting functions ==========

function Y = model1FC1GAT1FC(parameters, X, A, numHeads, training)
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1);
    Z1 = dropout(Z1, 0.1, training);
    
    weights1 = parameters.attn1.Weights;
    [Z2, ~] = graphAttention(Z1, A, weights1, numHeads.attn1, "cat");
    Z2 = elu(Z2) + Z1;
    
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z3);
    Z4 = dropout(Z4, 0.1, training);
    
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Z5 = elu(Z5);
    
    Y = decompSoftmax(Z5);
end

function [loss, gradients] = modelLossTransfer(parameters, A, TTrain, XTrain, numHeads, muY_pre, sigsqY_pre)
    % Forward without the final softmax (raw absolute-style outputs)
    Y_raw = model1FC1GAT1FC_raw(parameters, XTrain, A, numHeads, true);
    
    % Denormalize with pretrained GAT scalers (per-node)
    n = size(Y_raw, 1) / 3;
    Y_denorm = Y_raw;
    for i = 1:n
        i1 = (i-1)*3 + 1;
        Y_denorm(i1,   1) = Y_raw(i1,   1) * sqrt(sigsqY_pre(1)) + muY_pre(1);
        Y_denorm(i1+1, 1) = Y_raw(i1+1, 1) * sqrt(sigsqY_pre(2)) + muY_pre(2);
        Y_denorm(i1+2, 1) = Y_raw(i1+2, 1) * sqrt(sigsqY_pre(3)) + muY_pre(3);
    end
    
    % Re-normalize by sum of the three node estimates (fractional)
    Y_frac = Y_denorm;
    for i = 1:n
        i1 = (i-1)*3 + 1;
        i2 = i*3;
        s = sum(Y_denorm(i1:i2, 1));
        if s > 0
            Y_frac(i1:i2, 1) = Y_denorm(i1:i2, 1) / s;
        else
            Y_frac(i1:i2, 1) = 1/3;
        end
    end
    
    loss = mse(Y_frac, TTrain, 'DataFormat', 'BC');
    gradients = dlgradient(dlarray(loss), parameters);
end

function Y = model1FC1GAT1FC_raw(parameters, X, A, numHeads, training)
    % Matches pretrained GAT: Embedding1 → Embedding2 → attn → Decoder1 → Decoder2
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1);
    Z1 = dropout(Z1, 0.1, training);
    
    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = elu(Z2);
    Z2 = dropout(Z2, 0.1, training);
    
    weights1 = parameters.attn1.Weights;
    [Z3, ~] = graphAttention(Z2, A, weights1, numHeads.attn1, "cat");
    Z3 = elu(Z3) + Z2;
    
    Z4 = Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z4);
    Z4 = dropout(Z4, 0.1, training);
    
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = elu(Z5);   % raw output (no softmax)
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
    key   = pagemtimes(value, attentionWeights(:, 2, :));
    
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
    Z = 2 * rand(sz, className) - 1;
    bound = sqrt(6 / (numIn + numOut));
    weights = dlarray(bound * Z);
end

function parameter = initializeZeros(sz, className)
    if nargin < 2, className = 'single'; end
    parameter = dlarray(zeros(sz, className));
end

function B = MLR2(D, inter)
    n = size(D, 1);
    p = size(D, 2);
    if inter == 1
        X = [ones(n, 1), D(:, 1:p-1)];
    else
        X = D(:, 1:p-1);
    end
    Y = D(:, p);
    B = (X' * X) \ (X' * Y);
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

function [dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
          labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
          muX, sigsqX] = preprocessAllData(DR, AsoPlainGNN, nbatches)
    
    X = DR(:, 1:9);
    n = size(DR, 1);
    
    Y1 = [];
    AsGNN = [];
    AsData = [];
    Xe = [];
    u1L = [];
    
    for j = 1:n
        YAs3 = [DR(j,10)*DR(j,13)^2*pi/4, ...
                2*DR(j,11)*DR(j,14)^2*pi/4, ...
                2*DR(j,12)*DR(j,15)^2*pi/4];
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
    muY = [0 0 0];
    sigsqY = [1 1 1];
    
    [idxTrain, idxValidation, idxTest] = trainingPartitions(n, [0.7 0.15 0.15]);
    
    Cc = 50;
    b = Xe(:,1); h = Xe(:,2);
    ex = Xe(:,6); ey = Xe(:,7);
    Mx = Xe(:,8); My = Xe(:,9);
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
    Mxh = Mx./(h-Cc); Myb = My./(b-Cc);
    MxbMyh = 0.5*(Mxh+Myb);
    
    % Match pretrained GAT feature set (6 features)
    fcu = Xe(:,3); poc = Xe(:,4); Pu = Xe(:,5);
    features1 = [MxbMyh, fcu, poc, Pu, exy, Mxy];
    features2 = [Mxh,    fcu, poc, Pu, ex,  Mx];
    features3 = [Myb,    fcu, poc, Pu, ey,  My];
    
    numNodesGNN = 3;
    numFeatures = size(features1, 2);
    DataX = zeros(numNodesGNN, numFeatures, n);
    for i = 1:n
        DataX(:,:,i) = [features1(i,:); features2(i,:); features3(i,:)];
    end
    
    elements = [1 2 3; 2 3 1];
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements, 2)
        nodesForElement = elements(:, i);
        for node = nodesForElement
            adjacency(nodesForElement, node) = 1;
        end
    end
    adjacency = repmat(adjacency, [1 1 n]);
    
    adjacencyDataTrain = adjacency(:,:,idxTrain);
    DataXTrain = DataX(:,:,idxTrain);
    AsDataTrain = u1L(:, idxTrain)';
    
    adjacencyDataValidation = adjacency(:,:,idxValidation);
    DataXValidation = DataX(:,:,idxValidation);
    AsDataValidation = u1L(:, idxValidation)';
    
    adjacencyDataTest = adjacency(:,:,idxTest);
    DataXTest = DataX(:,:,idxTest);
    AsDataTest = u1L(:, idxTest)';
    
    [~, XTrain, labelsTrain] = preprocessData(adjacencyDataTrain, DataXTrain, AsDataTrain);
    [AValidation, XValidation, labelsValidation] = preprocessData(adjacencyDataValidation, DataXValidation, AsDataValidation);
    [ATest, XTest, labelsTest] = preprocessData(adjacencyDataTest, DataXTest, AsDataTest);
    
    muX = mean(XTrain);
    sigsqX = var(XTrain, 1);
    XTrain = (XTrain - muX) ./ sqrt(sigsqX);
    XValidation = (XValidation - muX) ./ sqrt(sigsqX);
    XTest = (XTest - muX) ./ sqrt(sigsqX);
    
    XTestPIGNN = dlarray(XTest);
    XValidationPIGNN = dlarray(XValidation);
    TValidation = labelsValidation;
    
    dataAsTest = AsGNN(idxTest)';
    AsLabelTest = AsData(idxTest);
    
    ngraphsTrain = size(XTrain, 1) / 3;
    ngraphsBatchTrain = fix(ngraphsTrain / nbatches);
    nnodesBatchTrain = ngraphsBatchTrain * 3;
    
    dsTrain = cell(nbatches, 3);
    for i = 1:nbatches
        i1 = (i-1)*nnodesBatchTrain + 1;
        i2 = i*nnodesBatchTrain;
        dsTrain{i, 1} = [];
        dsTrain{i, 2} = labelsTrain(i1:i2, :);
        dsTrain{i, 3} = dlarray(XTrain(i1:i2, :));
    end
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