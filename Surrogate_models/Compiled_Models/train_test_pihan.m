function [mse3cases,mre3cases,mae3cases,timeTraining]=train_test_pihan(EXCEL_FILE,...
    SHEET,DIR_TO_SAVE,seed,doTraining,pltCurves,pltReg)

% Physics-informed Heterogeneous Graph Attention Network (PIHAN)
% for rebar optimization in 3D-symmetric rectangular concrete columns.
% Based on the updated GATHAN1 workflow with the biaxial moment-resistance
% physics loss from the earlier PIHAN script.
%
% Additional inputs (physics-related):
%   warmUpEpochs, NrampUpEpochs, fullEpochs : epoch thresholds for loss weighting
%   lambdaU                                  : weight on data (BC) loss
%   lambdaM_base                             : base weight scale for moment-ratio physics loss
%   Es, ecu, Cc, dvs, minSep                 : material / geometric constants for resistance calc.

warmUpEpochs=10;
NrampUpEpochs=80;
fullEpochs=100;
lambdaU=1;
lambdaM_base=1e-5;
Es=200e3;
ecu=0.0035;
Cc=50;
dvs=10;
minSep=25;

rng(seed)

if ~exist(DIR_TO_SAVE, 'dir')
    mkdir(DIR_TO_SAVE);
end

nameModelHAN = ['PIHAN_As_3DSym_' SHEET];
nameNheadsHAN = ['nHeads_PIHAN_As_3DSym_' SHEET];
nameScalers = ['scalers_PIHAN_As_3DSym_' SHEET];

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
DR1 = table2array(T);

n = size(DR1, 1);
subsize = n;
idxSubData = ceil(rand(subsize, 1) * n);
DR = DR1(idxSubData, :);
n = size(DR, 1);

% Raw features for pretrained GAT
X = DR(:, 1:9);
AsoPlainGNN = extractdata(predictAso(X, 10, SHEET));

% XGBoost class prediction
[~, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsoPlainGNN, muX_CAXG, sigsqX_CAXG, nameClassMdl);

%% Process data for training, validation and testing
nSubBatches = 4;

classRebarTrain = 1;
[dsTrain1,muYClasses1,sigsqYClasses1,XTestPIGNN1,TValidation1,XValidationPIGNN1,...
labelsTest1,AValidation1,ATest1,dataAsTest1,AsLabelTest1,adjacencyDataTrain1,...
muXClass1,sigXClass1] = preprocessClassData(DR,AsoPlainGNN,classRDP,classRDP,...
nSubBatches,classRebarTrain);

classRebarTrain = 2;
[dsTrain2,muYClasses2,sigsqYClasses2,XTestPIGNN2,TValidation2,XValidationPIGNN2,...
labelsTest2,AValidation2,ATest2,dataAsTest2,AsLabelTest2,adjacencyDataTrain2,...
muXClass2,sigXClass2] = preprocessClassData(DR,AsoPlainGNN,classRDP,classRDP,...
nSubBatches,classRebarTrain);

classRebarTrain = 3;
[dsTrain3,muYClasses3,sigsqYClasses3,XTestPIGNN3,TValidation3,XValidationPIGNN3,...
labelsTest3,AValidation3,ATest3,dataAsTest3,AsLabelTest3,adjacencyDataTrain3,...
muXClass3,sigXClass3] = preprocessClassData(DR,AsoPlainGNN,classRDP,classRDP,...
nSubBatches,classRebarTrain);

if doTraining
    %% Training – parameter initialization (identical to GATHAN1)
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 32;
    numInputFeatures = size(XTestPIGNN3,2);

    % Embeddings
    sz = [numInputFeatures numHiddenFeatureMaps1];
    parameters.Embedding1.Weights = initializeGlorot(sz,numHiddenFeatureMaps1,numInputFeatures,"double");
    parameters.Embedding1.b = initializeZeros([1,numHiddenFeatureMaps1]);

    sz = [numInputFeatures numHiddenFeatureMaps2];
    parameters.Embedding2.Weights = initializeGlorot(sz,numHiddenFeatureMaps2,numInputFeatures,"double");
    parameters.Embedding2.b = initializeZeros([1,numHiddenFeatureMaps2]);

    sz = [numInputFeatures numHiddenFeatureMaps1];
    parameters.Embedding3.Weights = initializeGlorot(sz,numHiddenFeatureMaps1,numInputFeatures,"double");
    parameters.Embedding3.b = initializeZeros([1,numHiddenFeatureMaps1]);

    % Graph attention
    numHeads = struct;
    numHeads.attn1 = 4;
    numHeads.attn2 = 4;
    numHeads.attn3 = 4;

    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
    parameters.attn1.Weights.linearWeights = initializeGlorot(sz,numHiddenFeatureMaps2,numHiddenFeatureMaps2,'double');
    parameters.attn1.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2],1,2*numHiddenFeatureMaps2,'double');

    parameters.attn2.Weights.linearWeights = initializeGlorot(sz,numHiddenFeatureMaps2,numHiddenFeatureMaps2,'double');
    parameters.attn2.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2],1,2*numHiddenFeatureMaps2,'double');

    parameters.attn3.Weights.linearWeights = initializeGlorot(sz,numHiddenFeatureMaps2,numHiddenFeatureMaps2,'double');
    parameters.attn3.Weights.attentionWeights = initializeGlorot([numHiddenFeatureMaps2 2],1,2*numHiddenFeatureMaps2,'double');

    % Semantic attention
    hidden_dim_semantic = 32;
    parameters.SemanticAttention.WeightsClass{1} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
        hidden_dim_semantic, numHiddenFeatureMaps2, "double");
    parameters.SemanticAttention.WeightsClass{2} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
        hidden_dim_semantic, numHiddenFeatureMaps2, "double");
    parameters.SemanticAttention.WeightsClass{3} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
        hidden_dim_semantic, numHiddenFeatureMaps2, "double");
    parameters.SemanticAttention.SemanticQuery = initializeGlorot([hidden_dim_semantic, 1], ...
        1, hidden_dim_semantic, "double");

    % Decoders
    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
    parameters.Decoder1.Weights = initializeGlorot(sz,numHiddenFeatureMaps1,numHiddenFeatureMaps2,"double");
    parameters.Decoder1.b = initializeZeros([1,numHiddenFeatureMaps1]);

    numClasses = 1;
    sz = [numHiddenFeatureMaps1 numClasses];
    parameters.Decoder2.Weights = initializeGlorot(sz,numClasses,numHiddenFeatureMaps1,"double");
    parameters.Decoder2.b = initializeZeros([1,numClasses]);

    %% Initialize training
    averageGrad = [];
    averageSqGrad = [];

    if pltCurves
        monitor = trainingProgressMonitor( ...
            Metrics=["TrainingLoss","ValidationLoss"], ...
            Info="Epoch", ...
            XLabel="Iteration");
        groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"]);
    else
        monitor = [];
    end

    nbatches = nSubBatches * 3;
    numEpochs = floor(800 / nbatches);

    initialLearnRate = 0.02;
    learnRateDecay = 0.001;

    % Collect class data
    dsTrainClasses = {dsTrain1, dsTrain2, dsTrain3};
    muYClasses = {muYClasses1, muYClasses2, muYClasses3};
    sigsqYClasses = {sigsqYClasses1, sigsqYClasses2, sigsqYClasses3};
    XValidationPIGNN = {XValidationPIGNN1, XValidationPIGNN2, XValidationPIGNN3};
    XTestPIGNN = {XTestPIGNN1, XTestPIGNN2, XTestPIGNN3};
    AValidation = {AValidation1, AValidation2, AValidation3};
    TValidation = {TValidation1, TValidation2, TValidation3};
    adjacencyDataTrainClass = {adjacencyDataTrain1, adjacencyDataTrain2, adjacencyDataTrain3};

    lossHistory = [];
    lossValidationHistory = [];
    validationFrequency = 10;
    epoch = 0;
    iteration = 0;
    learningRate = initialLearnRate;
    itervalid = 0;
    totalBatchesPerEpoch = nSubBatches * 3;

    batchOrder = [];
    for classIdx = 1:3
        for batchIdx = 1:nSubBatches
            batchOrder = [batchOrder; classIdx, batchIdx];
        end
    end

    t1 = datetime;
    while epoch < numEpochs && ~(pltCurves && monitor.Stop)
        epoch = epoch + 1;
        shuffleIdx = randperm(totalBatchesPerEpoch);
        batchOrder = batchOrder(shuffleIdx, :);

        for batchPos = 1:totalBatchesPerEpoch
            iteration = iteration + 1;
            k = batchOrder(batchPos, 1);
            j = batchOrder(batchPos, 2);

            dsTrain = dsTrainClasses{k};
            adjacencyDataTrain = adjacencyDataTrainClass{k};
            classRebarTrain = k;

            XBCTrain = dsTrain{j, 1};
            TTrain = dsTrain{j, 2};
            XTrainPIGNN = dsTrain{j, 3};
            pdeCoeffsTrain = dsTrain{j, 4};

            ATrain = sparse([]);
            nnodesBatchTrain = size(XTrainPIGNN, 1);
            ngraphsBatchTrain = nnodesBatchTrain / 3;
            for iBatch = 1:ngraphsBatchTrain
                A = adjacencyDataTrain(:, :, iBatch);
                ATrain = blkdiag(ATrain, A);
            end

            % Physics-informed loss (biaxial moment resistance)
            [loss, gradients] = dlfeval(@modelLoss2fc1HGAT2fc, parameters, ...
                XBCTrain, ATrain, TTrain, XTrainPIGNN, pdeCoeffsTrain, numHeads, ...
                classRebarTrain, epoch, warmUpEpochs, NrampUpEpochs, fullEpochs, ...
                lambdaU, lambdaM_base, Es, ecu, Cc, dvs, minSep);

            lossHistory(iteration,1) = loss;

            [parameters, averageGrad, averageSqGrad] = ...
                adamupdate(parameters, gradients, averageGrad, averageSqGrad, iteration, learningRate);

            if pltCurves
                recordMetrics(monitor, iteration, TrainingLoss=loss);
                updateInfo(monitor, Epoch=epoch + " of " + numEpochs);
            end

            if iteration == 1 || mod(iteration, validationFrequency) == 0
                itervalid = itervalid + 1;
                valLossTotal = 0;
                valCount = 0;
                for valClass = 1:3
                    if ~isempty(XValidationPIGNN{valClass}) && ...
                       ~isempty(AValidation{valClass}) && ...
                       ~isempty(TValidation{valClass})
                        YValidation = model1FC1GAT1FC(parameters, XValidationPIGNN{valClass}, ...
                            AValidation{valClass}, numHeads, false, valClass);
                        valLoss = mse(YValidation, TValidation{valClass}, DataFormat="BC");
                        valLossTotal = valLossTotal + valLoss;
                        valCount = valCount + 1;
                    end
                end
                if valCount > 0
                    lossValidationHistory(itervalid,1) = valLossTotal / valCount;
                    if pltCurves
                        recordMetrics(monitor, iteration, ValidationLoss=lossValidationHistory(itervalid));
                    end
                end
            end

            learningRate = initialLearnRate / (1 + learnRateDecay * iteration / totalBatchesPerEpoch);
            if pltCurves
                monitor.Progress = 100 * epoch / numEpochs;
            end
        end

        for k = 1:3
            if ~isempty(dsTrainClasses{k})
                idx = randperm(nSubBatches);
                dsTrainClasses{k} = dsTrainClasses{k}(idx, :);
            end
        end
    end

    % Save
    save(fullfile(DIR_TO_SAVE, nameModelHAN), 'parameters');
    save(fullfile(DIR_TO_SAVE, nameNheadsHAN), 'numHeads');
    save(fullfile(DIR_TO_SAVE, nameScalers), ...
         'muYClasses1', 'sigsqYClasses1', 'muXClass1', 'sigXClass1', ...
         'muYClasses2', 'sigsqYClasses2', 'muXClass2', 'sigXClass2', ...
         'muYClasses3', 'sigsqYClasses3', 'muXClass3', 'sigXClass3');

    t2 = datetime;
    timeTraining = seconds(t2 - t1);
else
    timeTraining = 0;
    loadedModel = load(fullfile(DIR_TO_SAVE, [nameModelHAN '.mat']));
    parameters = loadedModel.parameters;
    loadedHeads = load(fullfile(DIR_TO_SAVE, [nameNheadsHAN '.mat']));
    numHeads = loadedHeads.numHeads;
    load(fullfile(DIR_TO_SAVE, [nameScalers '.mat']));
end

%% Test (identical evaluation block to GATHAN1)
classRebarTrain = 1;
YTest1 = model1FC1GAT1FC(parameters, XTestPIGNN1, ATest1, numHeads, false, classRebarTrain);
classRebarTrain = 2;
YTest2 = model1FC1GAT1FC(parameters, XTestPIGNN2, ATest2, numHeads, false, classRebarTrain);
classRebarTrain = 3;
YTest3 = model1FC1GAT1FC(parameters, XTestPIGNN3, ATest3, numHeads, false, classRebarTrain);

YTest = [YTest1; YTest2; YTest3];
labelsTest = [labelsTest1; labelsTest2; labelsTest3];

nGraphsTest = size(labelsTest,1)/3;
ntest = nGraphsTest;
dataAsTest = [dataAsTest1'; dataAsTest2'; dataAsTest3'];
AsLabelTest = [AsLabelTest1; AsLabelTest2; AsLabelTest3];

lossTest = mse(YTest, labelsTest, DataFormat="BC");
disp('MSE on portion distribution of reinforcement')
disp(lossTest)

% Denormalize
for i = 1:ntest
    i1 = (i-1)*3 + 1;
    i2 = i*3;
    YTest(i1:i2,1) = YTest(i1:i2,1) .* dataAsTest(i,1);
    labelsTest(i1:i2,1) = labelsTest(i1:i2,1) .* AsLabelTest(i,1);
end

%% Performance assessment – per rebar group
numNodesGNN = 3;
mre = []; mae = [];
YAo1 = dlarray([]); Ypvt1 = dlarray([]);
YAo2 = dlarray([]); Ypvt2 = dlarray([]);
YAo3 = dlarray([]); Ypvt3 = dlarray([]);
for i = 1:ntest
    i1 = (i-1)*numNodesGNN + 1;
    i2 = i*numNodesGNN;
    Ytl(i,:) = labelsTest(i1:i2,1)';
    Ypred(i,:) = extractdata(YTest(i1:i2,1))';

    [MRE1, MAE1] = computeErrors(Ytl(i,1), Ypred(i,1));
    [MRE2, MAE2] = computeErrors(Ytl(i,2), Ypred(i,2));
    [MRE3, MAE3] = computeErrors(Ytl(i,3), Ypred(i,3));
    mre = [mre; MRE1; MRE2; MRE3];
    mae = [mae; MAE1; MAE2; MAE3];

    YAo1 = [YAo1; dlarray(Ytl(i,1),"BC")];
    Ypvt1 = [Ypvt1; dlarray(Ypred(i,1),"BC")];
    YAo2 = [YAo2; dlarray(Ytl(i,2),"BC")];
    Ypvt2 = [Ypvt2; dlarray(Ypred(i,2),"BC")];
    YAo3 = [YAo3; dlarray(Ytl(i,3),"BC")];
    Ypvt3 = [Ypvt3; dlarray(Ypred(i,3),"BC")];
end
MRE_Group = mean(mre);
MAE_Group = mean(mae);
disp('MRE (per rebar group)')
disp(MRE_Group)
disp('MAE (per rebar group, mm^2)')
disp(MAE_Group)
MSE_Group = mse(YTest, labelsTest, DataFormat="BC");
disp('MSE (per rebar group)')
disp(MSE_Group)

% R coefficients + optional regression plots (group)
YAo1 = extractdata(YAo1); Ypvt1 = extractdata(Ypvt1);
[BT1] = MLR2([YAo1, Ypvt1], 0);
if BT1(1) > 1, BT1(1) = 1/BT1(1); end
YPT1 = BT1(1) .* YAo1;

YAo2 = extractdata(YAo2); Ypvt2 = extractdata(Ypvt2);
[BT2] = MLR2([YAo2, Ypvt2], 0);
if BT2(1) > 1, BT2(1) = 1/BT2(1); end
YPT2 = BT2(1) .* YAo2;

YAo3 = extractdata(YAo3); Ypvt3 = extractdata(Ypvt3);
[BT3] = MLR2([YAo3, Ypvt3], 0);
if BT3(1) > 1, BT3(1) = 1/BT3(1); end
YPT3 = BT3(1) .* YAo3;

disp('R coefficient - Corner rebars')
disp(BT1(1))
disp('R coefficient - Top - bottom rebars')
disp(BT2(1))
disp('R coefficient - Left - right rebars')
disp(BT3(1))

if pltReg
    pastel_gray = [0.663,0.663,0.663];
    pastel_green = [0.537,0.812,0.941];
    pastel_orange = [0.992,0.761,0.506];
    figure(9)
    subplot(1,3,1)
    plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo1],[0;YPT1],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
    xlabel('$Y$',interpreter='latex'); ylabel('$\hat{Y}$',interpreter='latex')
    title({'True vs PIHAN:','Corners'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)

    subplot(1,3,2)
    plot([0;YAo2],[0;Ypvt2],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo2],[0;YAo2],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo2],[0;YPT2],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
    xlabel('$Y$',interpreter='latex'); ylabel('$\hat{Y}$',interpreter='latex')
    title({'True vs PIHAN:','Top - Bottom'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)

    subplot(1,3,3)
    plot([0;YAo3],[0;Ypvt3],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo3],[0;YAo3],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo3],[0;YPT3],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT3(1))),'Y=T','Fit')
    xlabel('$Y$',interpreter='latex'); ylabel('$\hat{Y}$',interpreter='latex')
    title({'True vs PIHAN:','Left - right'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)
    axis([0 5100 0 6000])
end

% Option 3: half-corners added to both T/B and L/R
mre = []; mae = [];
YAo1 = dlarray([]); Ypvt1 = dlarray([]);
YAo2 = dlarray([]); Ypvt2 = dlarray([]);
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Ytl_i = labelsTest(i1:i2,1)';
    Ypred_i = extractdata(YTest(i1:i2,1))';
    Aopt1 = 0.5*Ytl_i(1) + Ytl_i(2);
    Apred1 = 0.5*Ypred_i(1) + Ypred_i(2);
    Aopt2 = 0.5*Ytl_i(1) + Ytl_i(3);
    Apred2 = 0.5*Ypred_i(1) + Ypred_i(3);
    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    [MRE2, MAE2] = computeErrors(Aopt2, Apred2);
    mre = [mre; MRE1; MRE2];
    mae = [mae; MAE1; MAE2];
    YAo1 = [YAo1; dlarray(Aopt1,"BC")];
    Ypvt1 = [Ypvt1; dlarray(Apred1,"BC")];
    YAo2 = [YAo2; dlarray(Aopt2,"BC")];
    Ypvt2 = [Ypvt2; dlarray(Apred2,"BC")];
end
MRE_TBLR = mean(mre);
MAE_TBLR = mean(mae);
disp('MRE - Top/Bottom + Left/Right (half corners)')
disp(MRE_TBLR)
disp('MAE - Top/Bottom + Left/Right (half corners, mm^2)')
disp(MAE_TBLR)

YAo1 = extractdata(YAo1); Ypvt1 = extractdata(Ypvt1);
[BT1] = MLR2([YAo1, Ypvt1], 0);
if BT1(1) > 1, BT1(1) = 1/BT1(1); end
YPT1 = BT1(1) .* YAo1;
YAo2 = extractdata(YAo2); Ypvt2 = extractdata(Ypvt2);
[BT2] = MLR2([YAo2, Ypvt2], 0);
if BT2(1) > 1, BT2(1) = 1/BT2(1); end
YPT2 = BT2(1) .* YAo2;

disp('R coefficient - Top/Bottom rebars')
disp(BT1(1))
disp('R coefficient - Left/Right rebars')
disp(BT2(1))

if pltReg
    figure(13)
    subplot(1,2,1)
    plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo1],[0;YPT1],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
    xlabel('$Y (mm^2)$',interpreter='latex'); ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
    title({'True vs PIHAN:','Top - Bottom'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)

    subplot(1,2,2)
    plot([0;YAo2],[0;Ypvt2],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo2],[0;YAo2],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo2],[0;YPT2],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
    xlabel('$Y (mm^2)$',interpreter='latex'); ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
    title({'True vs PIHAN:','Left - right'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)
    axis([0 5100 0 6000])
end

%% Whole cross-section
mre = []; mae = [];
YAo1 = dlarray([]); Ypvt1 = dlarray([]);
for i = 1:ntest
    i1 = (i-1)*numNodesGNN + 1; i2 = i*numNodesGNN;
    Ytl_i = labelsTest(i1:i2,1)';
    Ypred_i = extractdata(YTest(i1:i2,1))';
    Aopt1 = sum(Ytl_i);
    Apred1 = sum(Ypred_i);
    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    mre = [mre; MRE1];
    mae = [mae; MAE1];
    YAo1 = [YAo1; dlarray(Aopt1,"BC")];
    Ypvt1 = [Ypvt1; dlarray(Apred1,"BC")];
end
MRE_Total = mean(mre);
MAE_Total = mean(mae);
disp('MRE - Whole section')
disp(MRE_Total)
disp('MAE - Whole section (mm^2)')
disp(MAE_Total)

mse_real = mean((extractdata(YTest) - labelsTest).^2);
disp('MSE (real areas)')
disp(mse_real)

YAo1 = extractdata(YAo1); Ypvt1 = extractdata(Ypvt1);
[BT1] = MLR2([YAo1, Ypvt1], 0);
if BT1(1) > 1, BT1(1) = 1/BT1(1); end
YPT1 = BT1(1) .* YAo1;
disp('R coefficient - Whole section')
disp(BT1(1))

if pltReg
    figure(11)
    plot([0;YAo1],[0;Ypvt1],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo1],[0;YAo1],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo1],[0;YPT1],'-','Color',pastel_green,'LineWidth',2)
    legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
    xlabel('$Y$',interpreter='latex'); ylabel('$\hat{Y}$',interpreter='latex')
    title({'True vs PIHAN:','Whole section'},interpreter='latex'); grid on
    set(gca,'Fontname','Times New Roman','FontSize',16)
end

% Aggregated MSE for TBLR and Total
mse_vals_tblr = [];
mse_vals_total = [];
for i = 1:ntest
    i1 = (i-1)*3 + 1; i2 = i*3;
    Ytl_i = labelsTest(i1:i2,1)';
    Ypred_i = extractdata(YTest(i1:i2,1))';
    Aopt1 = 0.5*Ytl_i(1) + Ytl_i(2);
    Apred1 = 0.5*Ypred_i(1) + Ypred_i(2);
    Aopt2 = 0.5*Ytl_i(1) + Ytl_i(3);
    Apred2 = 0.5*Ypred_i(1) + Ypred_i(3);
    mse_vals_tblr = [mse_vals_tblr; (Aopt1-Apred1)^2; (Aopt2-Apred2)^2];
    mse_vals_total = [mse_vals_total; (sum(Ytl_i) - sum(Ypred_i))^2];
end
MSE_TBLR = mean(mse_vals_tblr);
MSE_Total = mean(mse_vals_total);

mre3cases = [MRE_Total; MRE_TBLR; MRE_Group];
mae3cases = [MAE_Total; MAE_TBLR; MAE_Group];
mse3cases = extractdata([MSE_Total; MSE_TBLR; MSE_Group]);

end

%% ======================== Physics-informed loss ========================
function [loss, gradients] = modelLoss2fc1HGAT2fc(parameters, ...
    XBCTrain, A, TTrain, XTrain, pdeCoeffs, numHeads, classRDP, epoch, ...
    warmUpEpochs, NrampUpEpochs, fullEpochs, lambdaU, lambdaM_base, ...
    Es, ecu, Cc, dvs, minSep)

    U_norm = model1FC1GAT1FC(parameters, XTrain, A, numHeads, true, classRDP);

    nmodels = size(pdeCoeffs, 2);
    U_denorm = U_norm;
    LossMRatio = 0;

    for nm = 1:nmodels
        idx = (nm-1)*3 + (1:3);
        Xnm = XBCTrain([(nm-1)*2+1:(nm-1)*2+2]', 1);

        M11 = pdeCoeffs(1, nm);
        M21 = pdeCoeffs(2, nm);
        L   = pdeCoeffs(3, nm);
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

        %% X-direction neutral axis & resistance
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

        %% Biaxial (load-contour / Bresler-style) residual
        Mxyratio = Mxratio + Myratio;
        MxyTarget = zeros(size(Mxyratio), "like", Mxyratio);
        lossMxyrMSE = mse(Mxyratio, MxyTarget);
        LossMRatio = LossMRatio + lossMxyrMSE / nmodels;
    end

    %% Data (boundary-condition) loss
    avLossBC = mse(U_norm, TTrain, 'DataFormat', 'BC');
    LossBC = lambdaU * avLossBC;

    %% Epoch-dependent weighting of physics loss
    warmUpEpochsMr = warmUpEpochs(1);
    NrampUpEpochsMr = NrampUpEpochs(1);
    fullEpochsMr = fullEpochs(1);

    if epoch < warmUpEpochsMr
        loss = LossBC;
    elseif epoch < NrampUpEpochsMr
        lambdaM = lambdaM_base - lambdaM_base / (NrampUpEpochsMr - warmUpEpochsMr) * ...
                  (epoch - warmUpEpochsMr);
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

%% ======================== Model forward pass (GATHAN1 style) ========================
function Y = model1FC1GAT1FC(parameters, X, A, numHeads, training, classRDP)
    if classRDP == 1
        Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
        Z1 = elu(Z1);
        weights1 = parameters.attn1.Weights;
        [Z21, ~] = graphAttention(Z1, A, weights1, numHeads.attn1, "cat");
        Z21 = elu(Z21) + Z1;
        Z22 = zeros(size(Z21), "like", Z21);
        Z23 = zeros(size(Z21), "like", Z21);
    elseif classRDP == 2
        Z1 = X * parameters.Embedding2.Weights + parameters.Embedding2.b;
        Z1 = elu(Z1);
        weights2 = parameters.attn2.Weights;
        [Z22, ~] = graphAttention(Z1, A, weights2, numHeads.attn2, "cat");
        Z22 = elu(Z22) + Z1;
        Z21 = zeros(size(Z22), "like", Z22);
        Z23 = zeros(size(Z22), "like", Z22);
    elseif classRDP == 3
        Z1 = X * parameters.Embedding3.Weights + parameters.Embedding3.b;
        Z1 = elu(Z1);
        weights3 = parameters.attn3.Weights;
        [Z23, ~] = graphAttention(Z1, A, weights3, numHeads.attn3, "cat");
        Z23 = elu(Z23) + Z1;
        Z21 = zeros(size(Z23), "like", Z23);
        Z22 = zeros(size(Z23), "like", Z23);
    end

    [Z2, ~] = semanticAttentionHAN([Z21, Z22, Z23], parameters.SemanticAttention, training);
    Z2 = elu(Z2);

    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z3);

    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Z5 = elu(Z5);

    Y = decompSoftmax(Z5);
end

function [aggregated_features, attention_weights] = semanticAttentionHAN(class_features, params, training)
    N = size(class_features, 1);
    D = size(class_features, 2) / 3;
    hidden_dim = size(params.WeightsClass{1}, 2);

    class_features_3d = reshape(class_features, N, 3, D);
    class_features_perm = permute(class_features_3d, [1, 3, 2]);
    W_tensor = cat(3, params.WeightsClass{1}, params.WeightsClass{2}, params.WeightsClass{3});
    transformed = pagemtimes(class_features_perm, W_tensor);

    query_reshaped = reshape(params.SemanticQuery, hidden_dim, 1, 1);
    attention_scores_3d = pagemtimes(transformed, query_reshaped);
    attention_scores = reshape(attention_scores_3d, N, 3);
    attention_weights = softmax(attention_scores, DataFormat="BC");
    attention_weights = dropout(attention_weights, 0.1, training);

    attention_weights_expanded = reshape(attention_weights, N, 3, 1);
    attention_weights_expanded = dlarray(attention_weights_expanded);
    aggregated_features = sum(class_features_3d .* attention_weights_expanded, 2);
    aggregated_features = reshape(aggregated_features, N, D);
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
        scale = 1 / (1 - Probability);
        Z = X * scale .* dropoutMask;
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
    arguments
        sz
        numOut
        numIn
        className = 'single'
    end
    Z = 2*rand(sz, className) - 1;
    bound = sqrt(6 / (numIn + numOut));
    weights = bound * Z;
    weights = dlarray(weights);
end

function parameter = initializeZeros(sz, className)
    arguments
        sz
        className = 'single'
    end
    parameter = zeros(sz, className);
    parameter = dlarray(parameter);
end

%% ======================== Supporting functions (from GATHAN1) ========================
function [features] = preprocessDataXBC(XBCData, NBC)
    features = [];
    for i = 1:size(XBCData, 3)
        X = XBCData(1:NBC, 1:NBC, i);
        X = diag(X);
        features = [features; X];
    end
end

function [adjacency, features, labels] = preprocessData(adjacencyData, XData, YData)
    [adjacency, features] = preprocessPredictors(adjacencyData, XData);
    labels = [];
    for i = 1:size(adjacencyData, 3)
        T = YData(i, :);
        labels = [labels; T'];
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

function [adjacency, features] = preprocessDataAsPlainGNN(adjacencyData, XData)
    [adjacency, features] = preprocessPredictorsAsPlainGNN(adjacencyData, XData);
end

function [adjacency, features] = preprocessPredictorsAsPlainGNN(adjacencyData, XData)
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

function [nodeSignals, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsGNN, muX, sigsqX, modelPath)
    numObservations = size(X, 1);
    b = X(:,1); h = X(:,2); fcu1 = X(:,3); pu1 = X(:,5);
    ex1 = X(:,6); ey1 = X(:,7); mux1 = X(:,8); muy1 = X(:,9);
    bhratio = b./h; b60 = 60./b; h60 = 60./h;
    punorm = pu1 ./ (b .* h .* fcu1);
    mux_norm = mux1 ./ (b.* h.^2 .* fcu1);
    muy_norm = muy1 ./ (h.* b.^2 .* fcu1);
    ex1_h = ex1./h; ey1_b = ey1./b;
    As = zeros(numObservations, 1);
    for i = 1:numObservations
        idx = (i-1)*3+1:i*3;
        As(i,1) = sum(AsGNN(idx,1));
    end
    features = [b, h, ex1, ey1, As, bhratio, b60, h60, punorm, mux_norm, muy_norm, ex1_h, ey1_b];
    features = (features - muX) ./ sqrt(sigsqX);
    if ~exist(modelPath, 'file')
        error('Model file %s not found.', modelPath);
    end
    classRDP = predict_xgboost_python(modelPath, features)';
    nodeSignals = zeros(numObservations, 3);
    for i = 1:numObservations
        if classRDP(i) == 1
            nodeSignals(i,:) = [1, 1, 0];
        elseif classRDP(i) == 2
            nodeSignals(i,:) = [1, 0, 1];
        elseif classRDP(i) == 3
            nodeSignals(i,:) = [1, 1, 1];
        else
            error('Invalid class prediction: %d', classRDP(i));
        end
    end
    nodeSignals = dlarray(nodeSignals);
end

function classRDP = predict_xgboost_python(modelPath, features)
    try
        py.importlib.import_module('xgboost');
    catch
        error('Python XGBoost package not found. Run: pip install xgboost');
    end
    try
        pyFeatures = py.numpy.array(features);
        xgb_model = py.xgboost.XGBClassifier();
        xgb_model.load_model(modelPath);
        pyPredictions = xgb_model.predict(pyFeatures);
        predictions_list = pyPredictions.tolist();
        classRDP = double(predictions_list) + 1;
    catch ME
        error('Failed to predict with Python XGBoost: %s', ME.message);
    end
end

function [adjacencyDataTrain, adjacencyDataValidation, adjacencyDataTest, ...
    ATrain, AValidation, ATest, labelsTrain, labelsValidation, labelsTest, ...
    XTrain, XValidation, XTest, muX, sigsqX] = dataTrainPIGNN(X, idxTrain, ...
    idxValidation, idxTest, adjacency, numNodesGNN, nodesAb1to3)

    n = length(X(:,1));
    numObservations = n;
    adjacency = repmat(adjacency, [1, 1, numObservations]);

    Cc = 50;
    b = X(:,1); h = X(:,2);
    ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
    exy = 0.5.*(ex+ey); Mxy = 0.5.*(Mx+My);
    Mxh = Mx./(h-Cc); Myb = My./(b-Cc); MxbMyh = 0.5.*(Mxh+Myb);

    features1 = [MxbMyh, X(:,4:5), exy, Mxy];
    features2 = [Mxh,    X(:,4:5), ex,  Mx];
    features3 = [Myb,    X(:,4:5), ey,  My];

    numFeatures = size(features1, 2);
    DataX = zeros(numNodesGNN, numFeatures, numObservations);
    for i = 1:numObservations
        features = [features1(i,:); features2(i,:); features3(i,:)];
        DataX(:,:,i) = features;
    end

    adjacencyDataTrain = adjacency(:,:,idxTrain);
    adjacencyDataValidation = adjacency(:,:,idxValidation);
    adjacencyDataTest = adjacency(:,:,idxTest);
    DataXTrain = DataX(:,:,idxTrain);
    DataXValidation = DataX(:,:,idxValidation);
    DataXTest = DataX(:,:,idxTest);
    AsDataTrain = nodesAb1to3(idxTrain,:);
    AsDataValidation = nodesAb1to3(idxValidation,:);
    AsDataTest = nodesAb1to3(idxTest,:);

    [ATrain, XTrain, labelsTrain] = preprocessData(adjacencyDataTrain, DataXTrain, AsDataTrain);
    [AValidation, XValidation, labelsValidation] = preprocessData(adjacencyDataValidation, DataXValidation, AsDataValidation);
    [ATest, XTest, labelsTest] = preprocessData(adjacencyDataTest, DataXTest, AsDataTest);

    muX = mean(XTrain);
    sigsqX = var(XTrain, 1);
    XTrain = (XTrain - muX)./sqrt(sigsqX);
    XValidation = (XValidation - muX)./sqrt(sigsqX);
    XTest = (XTest - muX)./sqrt(sigsqX);
    XTest = dlarray(XTest);
end

function [B] = MLR2(D, inter)
    n = length(D(:,1));
    p = length(D(1,:));
    if inter == 1
        X = [ones(n,1), D(:,1:p-1)];
    elseif inter == 0
        X = [D(:,1:p-1)];
    end
    Y = D(:,p);
    B = inv(X'*X)*X'*Y;
end

function Aso3 = predictAso(X, nbatches, SHEET)
    Ccx = 50; Ccy = 50;
    b = X(:,1); h = X(:,2); fcu = X(:,3); poc = X(:,4);
    Pu = X(:,5); ex = X(:,6); ey = X(:,7); Mx = X(:,8); My = X(:,9);
    exy = 0.5*(ex+ey); Mxy = 0.5*(Mx+My);
    Mxh = Mx./(h-Ccy); Myb = My./(b-Ccx); MxbMyh = 0.5*(Mxh+Myb);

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

    gatDir = 'GAT';
    nameGATAs = ['GAT_As_3DSym_' SHEET];
    nameGATNHeads = ['nHeads_GAT_As_3DSym_' SHEET];
    nameScalersGAT = ['scalers_GAT_As_3DSym_' SHEET];
    gatFile = fullfile(gatDir, [nameGATAs '.mat']);
    headsFile = fullfile(gatDir, [nameGATNHeads '.mat']);
    scalersFile = fullfile(gatDir, [nameScalersGAT '.mat']);

    if ~exist(gatFile, 'file') || ~exist(headsFile, 'file') || ~exist(scalersFile, 'file')
        error('Pretrained GAT files not found for sheet %s in folder %s.', SHEET, gatDir);
    end

    paramGAT = load(gatFile);
    numHeadsGAT = load(headsFile);
    scalersGAT = load(scalersFile);
    muX = scalersGAT.muX; sigsqX = scalersGAT.sigsqX;
    muY1 = scalersGAT.muY1; sigsqY1 = scalersGAT.sigsqY1;
    muY2 = scalersGAT.muY2; sigsqY2 = scalersGAT.sigsqY2;
    muY3 = scalersGAT.muY3; sigsqY3 = scalersGAT.sigsqY3;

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

function [ATest, XTest] = dataPlainGNN(features1, features2, features3, adjacency, numNodesGNN, muX, sigsqX)
    [numObservations, numFeatures] = size(features1);
    adjacency = repmat(adjacency, [1, 1, numObservations]);
    DataX = zeros(numNodesGNN, numFeatures, numObservations);
    for i = 1:numObservations
        features = [features1(i,:); features2(i,:); features3(i,:)];
        DataX(:,:,i) = features;
    end
    idxTest = 1:numObservations;
    adjacencyDataTest = adjacency(:,:,idxTest);
    DataXTest = DataX(:,:,idxTest);
    [ATest, XTest] = preprocessDataAsPlainGNN(adjacencyDataTest, DataXTest);
    XTest = (XTest - muX)./sqrt(sigsqX);
    XTest = dlarray(XTest);
end

function Y = GNNAsModel2FC1GAT2FC(parameters, X, A, numHeads)
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1);
    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = elu(Z2);
    weights1 = parameters.attn1.Weights;
    [Z3, ~] = graphAttention(Z2, A, weights1, numHeads.attn1, "cat");
    Z3 = relu(Z3);
    Z4 = Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = relu(Z4);
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = Z5;
end

function [dsTrain, muY, sigsqY, XTestPIGNN, TValidation, XValidationPIGNN, ...
    labelsTest, AValidation, ATest, dataAsTest, AsLabelTest, adjacencyDataTrain, ...
    meanXNL, sigsqXNL] = preprocessClassData(DR, AsoPlainGNN, classRDP_filter, classRDP, ...
    nbatches, classRebarTrain)

    X = DR(:,1:9);
    n = length(DR(:,1));
    Y1 = []; i = 0;
    AsGNN = []; AsData = []; Xe = []; fcu = []; b = []; h = [];
    Pu1 = []; L = []; Mxy = []; EI = []; EstimatedclassRebar = [];
    u1L = []; x0L = [];

    for j = 1:n
        YAs3(j,:) = [DR(j,10).*DR(j,13).^2*pi/4, ...
                     2*DR(j,11).*DR(j,14).^2*pi/4, ...
                     2*DR(j,12).*DR(j,15).^2*pi/4];
        As3(j,:) = YAs3(j,:) ./ sum(YAs3(j,:));
        j1 = (j-1)*3 + 1; j2 = j*3;
        if all([sum(As3(j,:)) > 0, classRDP_filter(j) == classRebarTrain])
            i = i + 1;
            AsGNN(1,i) = sum(AsoPlainGNN(j1:j2,1));
            AsData(i,1) = sum(YAs3(j,:));
            Xe(i,:) = X(j,:);
            fcu(1,i) = DR(j,3); b(1,i) = DR(j,1); h(1,i) = DR(j,2);
            Pu1(1,i) = DR(j,5);
            Mux1 = DR(j,8); Mux2 = DR(j,9);
            L(1,i) = 3000;
            Mxy(:,i) = [Mux1; Mux2];
            Ic = b(1,i)*h(1,i)^3/12;
            Ec = (3.46*sqrt(fcu(1,i)) + 3.21)*1e3;
            EI(1,i) = Ec*Ic;
            EstimatedclassRebar(:,i) = classRDP(j,:)';
            u1L(:,i) = As3(j,:);
            x0L(:,i) = [10, L(1,i)-10]';
            Y1 = [Y1; As3(j,:)];
        end
    end

    if i == 0
        dsTrain = {}; muY = [0,0,0]; sigsqY = [1,1,1];
        XTestPIGNN = []; TValidation = []; XValidationPIGNN = [];
        labelsTest = []; AValidation = []; ATest = [];
        dataAsTest = []; AsLabelTest = []; adjacencyDataTrain = [];
        meanXNL = []; sigsqXNL = [];
        return;
    end

    n = size(EI, 2);
    Y1_norm = Y1(:,1); Y2_norm = Y1(:,2); Y3_norm = Y1(:,3);
    targetNorm = false;
    if targetNorm
        muY1 = mean(Y1_norm); sigsqY1 = var(Y1_norm,1);
        muY2 = mean(Y2_norm); sigsqY2 = var(Y2_norm,1);
        muY3 = mean(Y3_norm); sigsqY3 = var(Y3_norm,1);
    else
        muY1 = 0; muY2 = 0; muY3 = 0;
        sigsqY1 = 1; sigsqY2 = 1; sigsqY3 = 1;
    end
    muY = [muY1, muY2, muY3];
    sigsqY = [sigsqY1, sigsqY2, sigsqY3];
    Y1(:,1) = (Y1_norm - muY1)./sqrt(sigsqY1);
    Y1(:,2) = (Y2_norm - muY2)./sqrt(sigsqY2);
    Y1(:,3) = (Y3_norm - muY3)./sqrt(sigsqY3);
    u1L(1,:) = (u1L(1,:) - muY1)./sqrt(sigsqY1);
    u1L(2,:) = (u1L(2,:) - muY2)./sqrt(sigsqY2);
    u1L(3,:) = (u1L(3,:) - muY3)./sqrt(sigsqY3);

    [idxTrain, idxValidation, idxTest] = trainingPartitions(n, [0.7 0.15 0.15]);
    X = x0L;
    dataMTrain = Mxy(:, idxTrain);
    dataLTrain = L(1, idxTrain);
    dataPuTrain = Pu1(1, idxTrain);
    dataEITrain = EI(1, idxTrain);
    databTrain = b(1, idxTrain);
    datahTrain = h(1, idxTrain);
    datafcuTrain = fcu(1, idxTrain);
    dataAsTrain = AsGNN(1, idxTrain);
    dataAsTest = AsGNN(1, idxTest);
    nodesAb1to3 = u1L';
    AsLabelTest = AsData(idxTest, 1);

    dataMTrain = dlarray(dataMTrain, "BC");
    dataLTrain = dlarray(dataLTrain, "BC");
    dataPuTrain = dlarray(dataPuTrain, "BC");
    dataEITrain = dlarray(dataEITrain, "BC");
    databTrain = dlarray(databTrain, "BC");
    datahTrain = dlarray(datahTrain, "BC");
    datafcuTrain = dlarray(datafcuTrain, "BC");
    dataAsTrain = dlarray(dataAsTrain, "BC");
    pdeCoeffsTrain = dlarray([dataMTrain, dataLTrain, dataEITrain, databTrain, ...
                              datahTrain, datafcuTrain, dataPuTrain, dataAsTrain], "BC");

    elements = [1 2 3; 2 3 1];
    numNodesGNN = 3;
    adjacency = zeros(numNodesGNN);
    for ii = 1:size(elements, 2)
        nodesForElement = elements(:, ii);
        for node = nodesForElement
            adjacency(nodesForElement, node) = 1;
        end
    end

    XBC = zeros(n, 2, 2);
    for ii = 1:n
        for jj = 1:2
            XBC(ii, jj, jj) = X(jj, ii);
        end
    end
    XBC = double(permute(XBC, [2 3 1]));
    XBCTrain = XBC(:,:, idxTrain);
    XBCTrain = preprocessDataXBC(XBCTrain, 2);

    [adjacencyDataTrain, adjacencyDataValidation, adjacencyDataTest, ATrain, ...
     AValidation, ATest, labelsTrain, labelsValidation, labelsTest, ...
     XTrainPIGNN, XValidationPIGNN, XTestPIGNN, meanXNL, sigsqXNL] = dataTrainPIGNN(...
     Xe, idxTrain, idxValidation, idxTest, adjacency, numNodesGNN, nodesAb1to3);

    TTrain = labelsTrain;
    TValidation = labelsValidation;
    XBCTrain = dlarray(XBCTrain);
    XTrainPIGNN = dlarray(XTrainPIGNN);
    XValidationPIGNN = dlarray(XValidationPIGNN);

    ngraphsTrain = size(XTrainPIGNN, 1)/3;
    ngraphsBatchTrain = fix(ngraphsTrain / nbatches);
    nnodesBatchTrain = ngraphsBatchTrain * 3;
    nBCBatchTrain = ngraphsBatchTrain * 2;
    dsTrain = cell(nbatches, 4);
    for ii = 1:nbatches
        i1 = (ii-1)*nnodesBatchTrain + 1;
        i2 = ii*nnodesBatchTrain;
        i11 = (ii-1)*nBCBatchTrain + 1;
        i21 = ii*nBCBatchTrain;
        i12 = (ii-1)*ngraphsBatchTrain + 1;
        i22 = ii*ngraphsBatchTrain;
        dsTrain{ii,1} = XBCTrain(i11:i21, :);
        dsTrain{ii,2} = TTrain(i1:i2, :);
        dsTrain{ii,3} = XTrainPIGNN(i1:i2, :);
        dsTrain{ii,4} = pdeCoeffsTrain(:, i12:i22);
    end
end

function [mre, mae] = computeErrors(Aopt, Apred)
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
    if isdlarray(mre), mre = extractdata(mre); end
    if isdlarray(mae), mae = extractdata(mae); end
end
