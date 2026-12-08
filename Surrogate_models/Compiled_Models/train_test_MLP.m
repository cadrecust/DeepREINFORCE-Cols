function [mse3cases, mae3cases, mre3cases, timeTraining] = train_test_MLP(EXCEL_FILE, SHEET, DIR_TO_SAVE_MLP, seed, doTraining, pltCurves, pltReg)
%TRAIN_TEST_MLP  Train or load a single-output MLP (total reinforcement area)
%   and evaluate on the test split.
%
%   [mse, mae, mre] = train_test_MLP(EXCEL_FILE, SHEET, DIR_TO_SAVE_MLP, ...
%                                    seed, doTraining, pltCurves, pltReg)
%
%   Returns scalar metrics for the total reinforcement area.

rng(seed)

if ~exist(DIR_TO_SAVE_MLP, 'dir')
    mkdir(DIR_TO_SAVE_MLP);
end
nameMLPs = ['MLP_As_' SHEET];

% Read data
T = readtable(EXCEL_FILE, 'Sheet', SHEET);
DR1 = table2array(T);
n = size(DR1, 1);
idxSubData = ceil(rand(n, 1) * n);
DR = DR1(idxSubData, :);

X = DR(:,1:9);
As = DR(:,18);

[labelsTrain, labelsValidation, labelsTest, ...
    sclTrain, sclValidation, sclTest, ...
    XTrain, XValidation, XTest] = dataTrainMLP(X, As);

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
    
    % Training setup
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
    
    t1=datetime;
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
    
    t2=datetime;
    timeTraining=seconds(t2-t1);
    save(fullfile(DIR_TO_SAVE_MLP, nameMLPs), 'parameters');
else
    timeTraining=0;
    loaded = load(fullfile(DIR_TO_SAVE_MLP, [nameMLPs '.mat']));
    parameters = loaded.parameters;
end

%% Test
[AsTest, labelAs] = predictAs(parameters, XTest, labelsTest, sclTest);
AsTest_num = extractdata(AsTest);
labelAs_num = labelAs;

mse3cases = [mse(AsTest, labelAs, 'DataFormat', 'BC'),NaN,NaN];
mae3cases = [mean(abs(AsTest_num - labelAs_num)),NaN,NaN];
mre3cases = [mean(abs(AsTest_num - labelAs_num) ./ max(abs(labelAs_num), eps)),NaN,NaN];

%% R plot (optional)
if pltReg
    YAo = labelAs_num;
    Ypvt = AsTest_num;
    [BT] = MLR2([YAo, Ypvt], 0);
    YPT = BT(1) .* YAo;
    
    pastel_gray = [0.663 0.663 0.663];
    pastel_green = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];
    
    figure
    plot([0; YAo], [0; Ypvt], 'o', 'Color', pastel_gray, 'LineWidth', 2)
    hold on
    plot([0; YAo], [0; YAo], '-', 'Color', pastel_orange, 'LineWidth', 2)
    plot([0; YAo], [0; YPT], '-', 'Color', pastel_green, 'LineWidth', 2)
    legend(sprintf('Data R = %.4f', BT(1)), 'Y=T', 'Fit')
    xlabel('$Y$', 'interpreter', 'latex')
    ylabel('$\hat{Y}$', 'interpreter', 'latex')
    title({'True vs MLP', 'Total reinforcement area'}, 'interpreter', 'latex')
    grid on
    set(gca, 'FontName', 'Times New Roman', 'FontSize', 16)
end
end

%% Local functions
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
