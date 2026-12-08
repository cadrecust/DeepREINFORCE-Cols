function [mse3cases, mae3cases, mre3cases, timeTraining] = train_test_MLP_TB_LR(EXCEL_FILE, SHEET, DIR_TO_SAVE_MLP, seed, doTraining, pltCurves, pltReg)
%TRAIN_TEST_MLP_TB_LR  Train or load two separate MLPs (TB and LR) and evaluate.
%
%   Returns 2x1 vectors: [Total; mean(TB,LR)]

rng(seed)

if ~exist(DIR_TO_SAVE_MLP, 'dir')
    mkdir(DIR_TO_SAVE_MLP);
end
nameMLP_TB = ['MLP_TB_' SHEET];
nameMLP_LR = ['MLP_LR_' SHEET];

T = readtable(EXCEL_FILE, 'Sheet', SHEET);
DR1 = table2array(T);
n = size(DR1, 1);
idxSubData = ceil(rand(n, 1) * n);
DR = DR1(idxSubData, :);

X = DR(:,1:9);
As2 = [0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,11).*DR(:,14).^2.*pi/4, ...
       0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,12).*DR(:,15).^2.*pi/4];

t1=datetime;
%% TB model
[AsTest_TB, labelAs_TB] = trainOneMLP(X, As2(:,1), doTraining, DIR_TO_SAVE_MLP, nameMLP_TB, pltCurves);
AsTest_TB_num = extractdata(AsTest_TB);
labelAs_TB_num = labelAs_TB;

%% LR model
[AsTest_LR, labelAs_LR] = trainOneMLP(X, As2(:,2), doTraining, DIR_TO_SAVE_MLP, nameMLP_LR, pltCurves);
AsTest_LR_num = extractdata(AsTest_LR);
labelAs_LR_num = labelAs_LR;

t2=datetime;
timeTraining=seconds(t2-t1);
%% Metrics
mse_TB = mse(AsTest_TB, labelAs_TB, 'DataFormat','BC');
mae_TB = mean(abs(AsTest_TB_num - labelAs_TB_num));
mre_TB = mean(abs(AsTest_TB_num - labelAs_TB_num) ./ max(abs(labelAs_TB_num), eps));

mse_LR = mse(AsTest_LR, labelAs_LR, 'DataFormat','BC');
mae_LR = mean(abs(AsTest_LR_num - labelAs_LR_num));
mre_LR = mean(abs(AsTest_LR_num - labelAs_LR_num) ./ max(abs(labelAs_LR_num), eps));

AsTest_tot = AsTest_TB_num + AsTest_LR_num;
labelAs_tot = labelAs_TB_num + labelAs_LR_num;
mse_Total = mean((AsTest_tot - labelAs_tot).^2);
mae_Total = mean(abs(AsTest_tot - labelAs_tot));
mre_Total = mean(abs(AsTest_tot - labelAs_tot) ./ max(abs(labelAs_tot), eps));

mse3cases = [mse_Total, mean([mse_TB mse_LR]), NaN];
mae3cases = [mae_Total, mean([mae_TB mae_LR]), NaN];
mre3cases = [mre_Total, mean([mre_TB mre_LR]), NaN];

disp('=== MLP_TB_LR ===')
fprintf('Total: MSE=%.6f MAE=%.6f MRE=%.6f\n', mse_Total, mae_Total, mre_Total);
fprintf('TB:    MSE=%.6f MAE=%.6f MRE=%.6f\n', mse_TB, mae_TB, mre_TB);
fprintf('LR:    MSE=%.6f MAE=%.6f MRE=%.6f\n', mse_LR, mae_LR, mre_LR);

%% Plots (optional)
if pltReg
    pastel_gray = [0.663 0.663 0.663];
    pastel_green = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];
    
    figure
    subplot(1,2,1)
    YAo = labelAs_TB_num; Ypvt = AsTest_TB_num;
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Top-Bottom')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
    
    subplot(1,2,2)
    YAo = labelAs_LR_num; Ypvt = AsTest_LR_num;
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Left-Right')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
    axis([0 5100 0 6000])
    
    figure
    YAo = labelAs_tot; Ypvt = AsTest_tot;
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Total (TB+LR)')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
end
end

function [AsTest, labelAs] = trainOneMLP(X, As, doTraining, dirToSave, nameMLPmdl, pltCurves)
    [labelsTrain, labelsValidation, labelsTest, ~, ~, sclTest, XTrain, XValidation, XTest] = dataTrainMLP(X, As);
    
    if doTraining
        parameters = struct;
        numHiddenFeatureMaps1 = 32;
        numHiddenFeatureMaps2 = 32;
        numInputFeatures = size(XTrain, 2);
        
        parameters.Embedding1.Weights = initializeGlorot([numInputFeatures numHiddenFeatureMaps1], numHiddenFeatureMaps1, numInputFeatures, "double");
        parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);
        
        parameters.Embedding2.Weights = initializeGlorot([numHiddenFeatureMaps1 numHiddenFeatureMaps2], numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
        parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);
        
        parameters.Decoder1.Weights = initializeGlorot([numHiddenFeatureMaps2 1], 1, numHiddenFeatureMaps2, "double");
        parameters.Decoder1.b = initializeZeros([1, 1]);
        
        nbatches = 4;
        nTrain = size(XTrain, 1);
        numEpochs = floor(800 / nbatches);
        initialLearnRate = 0.02;
        learnRateDecay = 0.001;
        nBatchTrain = fix(nTrain / nbatches);
        
        XTrain = dlarray(XTrain);
        XValidation = dlarray(XValidation);
        TTrain = labelsTrain;
        TValidation = labelsValidation;
        
        dsTrain = cell(nbatches, 2);
        for i = 1:nbatches
            i1 = (i-1)*nBatchTrain + 1;
            i2 = i * nBatchTrain;
            dsTrain{i,1} = XTrain(i1:i2, :);
            dsTrain{i,2} = TTrain(i1:i2, :);
        end
        
        validationFrequency = 10;
        iteration = 0;
        epoch = 0;
        learningRate = initialLearnRate;
        trailingAvg = [];
        trailingAvgSq = [];
        
        if pltCurves
            monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                              Info="Epoch", XLabel="Iteration");
            groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);
        else
            monitor = [];
        end
        
        while epoch < numEpochs && ~(pltCurves && monitor.Stop)
            epoch = epoch + 1;
            for j = 1:nbatches
                iteration = iteration + 1;
                Xb = dsTrain{j,1};
                Tb = dsTrain{j,2};
                
                [loss, gradients] = dlfeval(@modelLoss, parameters, Xb, Tb);
                [parameters, trailingAvg, trailingAvgSq] = adamupdate(parameters, gradients, ...
                    trailingAvg, trailingAvgSq, iteration, learningRate);
                
                if pltCurves
                    recordMetrics(monitor, iteration, TrainingLoss=loss);
                end
                
                if iteration == 1 || mod(iteration, validationFrequency) == 0
                    YValidation = modelMLP(parameters, XValidation);
                    lossValidation = mse(YValidation, TValidation, 'DataFormat', 'BC');
                    if pltCurves
                        recordMetrics(monitor, iteration, ValidationLoss=lossValidation);
                    end
                end
            end
            dsTrain = dsTrain(randperm(nbatches), :);
            if pltCurves
                updateInfo(monitor, Epoch=(epoch + " of " + numEpochs));
                monitor.Progress = 100 * (epoch / numEpochs);
            end
            learningRate = initialLearnRate / (1 + learnRateDecay * epoch);
        end
        
        save(fullfile(dirToSave, nameMLPmdl), 'parameters');
    else
        loaded = load(fullfile(dirToSave, [nameMLPmdl '.mat']));
        parameters = loaded.parameters;
    end
    
    [AsTest, labelAs] = predictAs(parameters, XTest, labelsTest, sclTest);
end

function Y = modelMLP(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Y  = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function [loss, gradients] = modelLoss(parameters, X, T)
    Y = modelMLP(parameters, X);
    loss = mse(Y, T, 'DataFormat', 'BC');
    gradients = dlgradient(loss, parameters);
end

function [As, labelAs] = predictAs(parameters, XTest, labelsTest, sclTest)
    YTest = modelMLP(parameters, XTest);
    As = YTest ./ sclTest;
    labelAs = labelsTest ./ sclTest;
end

function weights = initializeGlorot(sz,numOut,numIn,className)

arguments
    sz
    numOut
    numIn
    className = 'single'
end

Z = 2*rand(sz,className) - 1;
bound = sqrt(6 / (numIn + numOut));

weights = bound * Z;
weights = dlarray(weights);

end

function parameter = initializeZeros(sz,className)

arguments
    sz
    className = 'single'
end

parameter = zeros(sz,className);
parameter = dlarray(parameter);

end
function varargout = trainingPartitions(numObservations, splits)
    numPartitions = numel(splits);   % <-- add this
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

function [labelsTrain, labelsValidation, labelsTest, sclTrain, sclVal, sclTest, XTrain, XValidation, XTest] = dataTrainMLP(X, As)
    numObservations = size(X, 1);
    [idxTrain, idxValidation, idxTest] = trainingPartitions(numObservations, [0.7 0.15 0.15]);
    
    Cc = 50;
    b = X(:,1); h = X(:,2); fcu = X(:,3); Pu = X(:,5); Mx = X(:,8); My = X(:,9);
    Pnorm = abs(Pu)./(b.*h.*fcu);
    Mxh = Mx./(b.*h.^2.*fcu);
    Myb = My./(h.*b.^2.*fcu);
    features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];
    
    XTrain = features(idxTrain,:);
    XValidation = features(idxValidation,:);
    XTest = features(idxTest,:);
    
    sclTrain = (500./fcu(idxTrain))./(b(idxTrain).*h(idxTrain));
    labelsTrain = As(idxTrain) .* sclTrain;
    
    sclVal = (500./fcu(idxValidation))./(b(idxValidation).*h(idxValidation));
    labelsValidation = As(idxValidation) .* sclVal;
    
    sclTest = (500./fcu(idxTest))./(b(idxTest).*h(idxTest));
    labelsTest = As(idxTest) .* sclTest;
    
    XTest = dlarray(XTest);
end

function B = MLR2(D, inter)
    if inter == 1
        X = [ones(size(D,1),1), D(:,1:end-1)];
    else
        X = D(:,1:end-1);
    end
    Y = D(:,end);
    B = (X'*X) \ (X'*Y);
end
