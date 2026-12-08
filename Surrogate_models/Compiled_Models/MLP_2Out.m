clear all
clc
%% MLP for optimization design of rebar in Rectangular Concrete columns
%% Single MLP with 2 outputs: Top-Bottom and Left-Right reinforcement areas

doTraining = true;

%% Load data
DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
EXCEL_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');
SHEET = 'N_3000';          % change as needed (N_1000, N_5000, ...)

DIR_TO_SAVE_MLP = 'MLP_2Out';
if ~exist(DIR_TO_SAVE_MLP, 'dir')
    mkdir(DIR_TO_SAVE_MLP);
end
nameMLPs = ['MLP_2Out_' SHEET];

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

% Input features
X = DR(:,1:9);
As = DR(:,18);  % total reinforcement (for reference)
As2 = [0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,11).*DR(:,14).^2.*pi/4, ...
       0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,12).*DR(:,15).^2.*pi/4];  % [TB, LR]

%% Train single MLP with 2 outputs (TB and LR)
[AsTest, labelAs] = TrainMLPCols2Out(X, As2, doTraining, DIR_TO_SAVE_MLP, nameMLPs);

nTest = size(AsTest, 1);

%% Error metrics: MSE, MAE, MRE for TB, LR, and Total (sum)
% Total from sum of the two contributions
AsTest_total = sum(AsTest, 2);
labelAs_total = sum(labelAs, 2);

% Extract numeric data for MAE/MRE (mse handles dlarray)
AsTest_num = extractdata(AsTest);
labelAs_num = labelAs;
AsTest_total_num = extractdata(AsTest_total);
labelAs_total_num = labelAs_total;

% Top-Bottom
mse_TB = mse(AsTest(:,1), labelAs(:,1), 'DataFormat', 'BC');
mae_TB = mean(abs(AsTest_num(:,1) - labelAs_num(:,1)));
mre_TB = mean(abs(AsTest_num(:,1) - labelAs_num(:,1)) ./ max(abs(labelAs_num(:,1)), eps));

% Left-Right
mse_LR = mse(AsTest(:,2), labelAs(:,2), 'DataFormat', 'BC');
mae_LR = mean(abs(AsTest_num(:,2) - labelAs_num(:,2)));
mre_LR = mean(abs(AsTest_num(:,2) - labelAs_num(:,2)) ./ max(abs(labelAs_num(:,2)), eps));

% Total
mse_Total = mse(AsTest_total, labelAs_total, 'DataFormat', 'BC');
mae_Total = mean(abs(AsTest_total_num - labelAs_total_num));
mre_Total = mean(abs(AsTest_total_num - labelAs_total_num) ./ max(abs(labelAs_total_num), eps));

disp('=== Error Metrics (Test Set) ===')
fprintf('Top-Bottom: MSE = %.6f, MAE = %.6f, MRE = %.6f\n', mse_TB, mae_TB, mre_TB);
fprintf('Left-Right: MSE = %.6f, MAE = %.6f, MRE = %.6f\n', mse_LR, mae_LR, mre_LR);
fprintf('Total (TB+LR): MSE = %.6f, MAE = %.6f, MRE = %.6f\n', mse_Total, mae_Total, mre_Total);

%% Performance assessment - R coefficient and plots for TB and LR

% Define pastel colors
pastel_gray = [0.663,0.663,0.663];
pastel_green = [0.537,0.812,0.941];
pastel_orange = [0.992,0.761,0.506];

% --- Top-Bottom ---
YAo1 = [];
Ypvt1 = [];
for i = 1:nTest
    YAo1 = [YAo1; labelAs_num(i,1)];
    Ypvt1 = [Ypvt1; AsTest_num(i,1)];
end
[BT1] = MLR2([YAo1, Ypvt1], 0);
YPT1 = BT1(1) .* YAo1;

disp('R coefficient - Top-Bottom')
disp(BT1(1))

% --- Left-Right ---
YAo2 = [];
Ypvt2 = [];
for i = 1:nTest
    YAo2 = [YAo2; labelAs_num(i,2)];
    Ypvt2 = [Ypvt2; AsTest_num(i,2)];
end
[BT2] = MLR2([YAo2, Ypvt2], 0);
YPT2 = BT2(1) .* YAo2;

disp('R coefficient - Left-Right')
disp(BT2(1))

% --- Total ---
YAoT = [];
YpvtT = [];
for i = 1:nTest
    YAoT = [YAoT; labelAs_total_num(i)];
    YpvtT = [YpvtT; AsTest_total_num(i)];
end
[BTT] = MLR2([YAoT, YpvtT], 0);
YPTT = BTT(1) .* YAoT;

disp('R coefficient - Total (TB+LR)')
disp(BTT(1))

%% Plots
figure(14)
subplot(1,2,1)
plot([0; YAo1], [0; Ypvt1], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo1], [0; YAo1], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo1], [0; YPT1], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT1(1))), 'Y=T', 'Fit')
xlabel('$Y (mm^2)$', 'interpreter', 'latex')
ylabel('$\hat{Y} (mm^2)$', 'interpreter', 'latex')
title({'True vs MLP solution:', 'Optimum rebar area of a Column', 'Top - Bottom'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16);

subplot(1,2,2)
plot([0; YAo2], [0; Ypvt2], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAo2], [0; YAo2], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAo2], [0; YPT2], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BT2(1))), 'Y=T', 'Fit')
xlabel('$Y (mm^2)$', 'interpreter', 'latex')
ylabel('$\hat{Y} (mm^2)$', 'interpreter', 'latex')
title({'True vs MLP solution:', 'Optimum rebar area of a Column', 'Left - Right'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16);
axis([0 5100 0 6000])

% Optional total plot
figure(15)
plot([0; YAoT], [0; YpvtT], 'o', 'Color', pastel_gray, 'LineWidth', 2)
hold on
plot([0; YAoT], [0; YAoT], '-', 'Color', pastel_orange, 'LineWidth', 2)
plot([0; YAoT], [0; YPTT], '-', 'Color', pastel_green, 'LineWidth', 2)
legend(strcat('Data R = ', num2str(BTT(1))), 'Y=T', 'Fit')
xlabel('$Y (mm^2)$', 'interpreter', 'latex')
ylabel('$\hat{Y} (mm^2)$', 'interpreter', 'latex')
title({'True vs MLP solution:', 'Optimum rebar area of a Column', 'Total (TB+LR)'}, 'interpreter', 'latex')
grid on
set(gca, 'Fontname', 'Times New Roman', 'FontSize', 16);

%% Function appendix

function [AsTest, labelAs] = TrainMLPCols2Out(X, As, doTraining, dirToSave, nameMLPmdl)
% As is expected to be N x 2 (TB, LR)

[labelsTrain, labelsValidation, labelsTest, ...
    sclTrain, sclValidation, sclTest, ...
    XTrain, XValidation, XTest] = dataTrainMLP(X, As);

if doTraining
    %% Training
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 32;
    numInputFeatures = size(XTrain, 2);
    numClasses = size(labelsTrain, 2);  % 2 outputs
    
    % Embedding1
    sz = [numInputFeatures numHiddenFeatureMaps1];
    parameters.Embedding1.Weights = initializeGlorot(sz, numHiddenFeatureMaps1, numInputFeatures, "double");
    parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);
    
    % Embedding2
    sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
    parameters.Embedding2.Weights = initializeGlorot(sz, numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
    parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);
    
    % Decoder (correct size from Embedding2)
    sz = [numHiddenFeatureMaps2 numClasses];
    parameters.Decoder1.Weights = initializeGlorot(sz, numClasses, numHiddenFeatureMaps2, "double");
    parameters.Decoder1.b = initializeZeros([1, numClasses]);
    
    %% Initialize training
    monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                      Info="Epoch", ...
                                      XLabel="Iteration");
    groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"])
    
    %% Specify training parameters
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
    
    %% Start training
    validationFrequency = 10;
    iteration = 0;
    epoch = 0;
    learningRate = initialLearnRate;
    trailingAvg = [];
    trailingAvgSq = [];
    
    while epoch < numEpochs && ~monitor.Stop
        epoch = epoch + 1;
        for j = 1:nbatches
            iteration = iteration + 1;
            
            Xb = dsTrain{j,1};
            Tb = dsTrain{j,2};
            
            % Evaluate the model loss and gradients.
            [loss, gradients] = dlfeval(@modelLoss, parameters, Xb, Tb);
            
            % Update the network parameters using the Adam optimizer.
            [parameters, trailingAvg, trailingAvgSq] = adamupdate(parameters, gradients, ...
                trailingAvg, trailingAvgSq, iteration, learningRate);
            
            % Record the training loss.
            recordMetrics(monitor, iteration, TrainingLoss=loss);
            
            % Display the validation metrics.
            if iteration == 1 || mod(iteration, validationFrequency) == 0
                YValidation = modelMLP(parameters, XValidation);
                lossValidation = mse(YValidation, TValidation, 'DataFormat', 'BC');
                recordMetrics(monitor, iteration, ValidationLoss=lossValidation);
            end
        end
        
        idx = randperm(nbatches);
        dsTrain = dsTrain(idx, :);
        
        updateInfo(monitor, Epoch=(epoch + " of " + numEpochs));
        learningRate = initialLearnRate / (1 + learnRateDecay * epoch);
        monitor.Progress = 100 * (epoch / numEpochs);
    end
    
    save(fullfile(dirToSave, nameMLPmdl), 'parameters')
    
else
    loaded = load(fullfile(dirToSave, [nameMLPmdl '.mat']));
    parameters = loaded.parameters;
end

%% Test
[AsTest, labelAs] = predictAs(parameters, XTest, labelsTest, sclTest);
end

function Y = modelMLP(parameters, X)
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = sigmoid(Z1);
    
    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = sigmoid(Z2);
    
    % Decoder
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Y = Z3;
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function [loss, gradients] = modelLoss(parameters, XTrain, TTrain)
    Y = modelMLP(parameters, XTrain);
    avLossBC = mse(Y, TTrain, 'DataFormat', 'BC');
    lambdaU = 1;
    loss = lambdaU * avLossBC;
    loss = dlarray(loss);
    gradients = dlgradient(loss, parameters);
end

function [As, labelAs] = predictAs(parameters, XTest, labelsTest, sclTest)
    YTest = modelMLP(parameters, XTest);
    As = YTest ./ sclTest;
    labelAs = labelsTest ./ sclTest;
end

function weights = initializeGlorot(sz, numOut, numIn, className)
    arguments
        sz
        numOut
        numIn
        className = 'single'
    end
    Z = 2 * rand(sz, className) - 1;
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

function [labelsTrain, labelsValidation, labelsTest, ...
            sclTrain, sclVal, sclTest, ...
            XTrain, XValidation, XTest] = dataTrainMLP(X, As)
% As can be N x 1 or N x K (multi-output)

numObservations = length(X(:,1));
[idxTrain, idxValidation, idxTest] = trainingPartitions(numObservations, [0.7, 0.15, 0.15]);

%% Features
Cc = 50;
b = X(:,1);
h = X(:,2);
fcu = X(:,3);
Pu = X(:,5);
Mx = X(:,8);
My = X(:,9);

Pnorm = abs(Pu) ./ (b .* h .* fcu);
Mxh = Mx ./ (b .* h.^2 .* fcu);
Myb = My ./ (h .* b.^2 .* fcu);

features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

%% Partition of data
XTrain = features(idxTrain, :);
XValidation = features(idxValidation, :);
XTest = features(idxTest, :);

% Scaling factor (same for all outputs)
sclTrain = (500 ./ fcu(idxTrain, :)) ./ (b(idxTrain, :) .* h(idxTrain, :));
labelsTrain = As(idxTrain, :) .* sclTrain;  % broadcasts if multi-column

sclVal = (500 ./ fcu(idxValidation, :)) ./ (b(idxValidation, :) .* h(idxValidation, :));
labelsValidation = As(idxValidation, :) .* sclVal;

sclTest = (500 ./ fcu(idxTest, :)) ./ (b(idxTest, :) .* h(idxTest, :));
labelsTest = As(idxTest, :) .* sclTest;

XTest = dlarray(XTest);
end

function [B] = MLR2(D, inter)
    n = length(D(:,1));
    p = length(D(1,:));
    if inter == 1
        X = [ones(n,1), D(:,1:p-1)];
    elseif inter == 0
        X = D(:,1:p-1);
    end
    Y = D(:,p);
    B = inv(X' * X) * X' * Y;
end
