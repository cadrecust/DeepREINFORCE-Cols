clear all
clc
%% MLP for optimization design of rebar in Rectangular Concrete columns
%% Single output: total reinforcement area

doTraining = true;

%% Load data

DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
EXCEL_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');
SHEET = 'N_3000';          % change as needed (N_1000, N_5000, ...)

DIR_TO_SAVE_MLP = 'MLP';
if ~exist(DIR_TO_SAVE_MLP, 'dir')
    mkdir(DIR_TO_SAVE_MLP);
end
nameMLPs = ['MLP_As_' SHEET];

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
As = DR(:,18);

[labelsTrain,labelsValidation,labelsTest,...
    sclTrain,sclValidation,sclTest,...
    XTrain,XValidation,XTest]=dataTrainMLP(X,As(:,1));

if doTraining
    %% Training
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 32;
    numInputFeatures = size(XTrain,2);
    
    % Node embedding / Fully connected layer
    sz = [numInputFeatures numHiddenFeatureMaps1];
    numOut = numHiddenFeatureMaps1;
    numIn = numInputFeatures;
    
    parameters.Embedding1.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Embedding1.b = initializeZeros([1,numOut]);
    
    % Node embedding / Fully connected layer
    sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
    numOut = numHiddenFeatureMaps2;
    numIn = numHiddenFeatureMaps1;
    
    parameters.Embedding2.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Embedding2.b = initializeZeros([1,numOut]);
    
    % Decoder (fixed size to match Embedding2)
    numClasses = 1;
    sz = [numHiddenFeatureMaps2 numClasses];
    numOut = numClasses;
    numIn = numHiddenFeatureMaps2;
    
    parameters.Decoder1.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Decoder1.b = initializeZeros([1,numOut]);
    
    %% Initialize training
    monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                      Info="Epoch", ...
                                      XLabel="Iteration");
    
    groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"])
    
    %% Specify training parameters
    nbatches=4;
    nTrain = size(XTrain,1);
    numEpochs = floor(800/nbatches);
    
    initialLearnRate = 0.02;
    learnRateDecay = 0.001;

    nBatchTrain=fix(nTrain/nbatches);
    
    XTrain = dlarray(XTrain);
    XValidation = dlarray(XValidation);
    TTrain = labelsTrain;
    TValidation = labelsValidation;
    dsTrain=cell(nbatches,2);
    for i=1:nbatches
        i1=(i-1)*nBatchTrain+1;
        i2=(i)*nBatchTrain;
    
        dsTrain{i,1}=XTrain(i1:i2,:);
        dsTrain{i,2}=TTrain(i1:i2,:);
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
        for j = 1:  nbatches
            iteration = iteration + 1;
            
            Xb=dsTrain{j,1};
            Tb=dsTrain{j,2};
            
            % Evaluate the model loss and gradients.
            [loss,gradients] = dlfeval(@modelLoss,parameters,Xb,Tb);
        
            % Update the network parameters using the Adam optimizer.
            [parameters,trailingAvg,trailingAvgSq] = adamupdate(parameters,gradients, ...
                trailingAvg,trailingAvgSq,iteration,learningRate);
        
            % Record the training loss and epoch.
            recordMetrics(monitor,iteration,TrainingLoss=loss);
            
            % Display the validation metrics.
            if iteration == 1 || mod(iteration,validationFrequency) == 0
                YValidation = modelMLP(parameters,XValidation);
                lossValidation = mse(YValidation,TValidation,DataFormat="BC") ;
                recordMetrics(monitor,iteration,ValidationLoss=lossValidation);
            end
        end
        
        idx=randperm(nbatches);
        dsTrain=dsTrain(idx,:);
    
        updateInfo(monitor,Epoch=(epoch+" of "+numEpochs));
        learningRate = initialLearnRate / (1+learnRateDecay*epoch);
        monitor.Progress = 100*(epoch/numEpochs);
    end
    
    save(fullfile(DIR_TO_SAVE_MLP, nameMLPs), 'parameters')

else
    loaded=load(fullfile(DIR_TO_SAVE_MLP, [nameMLPs '.mat']));
    parameters = loaded.parameters;
end

%% Test
[AsTest,labelAs]=predictAs(parameters,XTest,labelsTest,sclTest);
nTest=size(AsTest,1);

%% Error metrics: MSE, MAE, MRE for total reinforcement
AsTest_num = extractdata(AsTest);
labelAs_num = labelAs;

mse_Total = mse(AsTest, labelAs, 'DataFormat','BC');
mae_Total = mean(abs(AsTest_num - labelAs_num));
mre_Total = mean(abs(AsTest_num - labelAs_num) ./ max(abs(labelAs_num), eps));

disp('=== Error Metrics (Test Set) - Total Reinforcement ===')
fprintf('MSE = %.6f, MAE = %.6f, MRE = %.6f\n', mse_Total, mae_Total, mre_Total);

%% Performance assessment - R coefficient (Whole cross-section)
YAo1 = [];
Ypvt1 = [];
for i=1:nTest
    YAo1 = [YAo1; labelAs_num(i)];
    Ypvt1 = [Ypvt1; AsTest_num(i)];
end
[BT1]=MLR2([YAo1, Ypvt1],0);
YPT1=BT1(1).*YAo1;

disp('R coefficient - Whole section')
disp(BT1(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663];
pastel_green = [0.537,0.812,0.941];
pastel_orange = [0.992,0.761,0.506];

figure(11)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
legend(strcat('Data R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs MLP ', ' solution:'),'Optimum rebar area of a Column',...
    'Whole section'},interpreter='latex') 
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

%% Function appendix
function Y = modelMLP(parameters,X)
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = sigmoid(Z1);
    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = sigmoid(Z2);
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Y = Z3 ;
end
function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end
function [loss, gradients] = modelLoss(parameters, XTrain,TTrain)
    Y = modelMLP(parameters,XTrain);
    avLossBC = mse(Y, TTrain, 'DataFormat','BC');
    lambdaU = 1;
    loss = lambdaU*avLossBC ;
    loss = dlarray(loss);
    gradients = dlgradient(loss, parameters);
end

function [As,labelAs]=predictAs(parameters,XTest,labelsTest,sclTest)
    YTest = modelMLP(parameters,XTest);
    As = YTest./sclTest;
    labelAs= labelsTest./sclTest;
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

function varargout = trainingPartitions(numObservations,splits)
    numPartitions = numel(splits);
    varargout = cell(1,numPartitions);
    idx = randperm(numObservations);
    idxEnd = 0;
    for i = 1:numPartitions-1
        idxStart = idxEnd + 1;
        idxEnd = idxStart + floor(splits(i)*numObservations) - 1;
        varargout{i} = idx(idxStart:idxEnd);
    end
    varargout{end} = idx(idxEnd+1:end);
end

function [labelsTrain,labelsValidation,labelsTest,...
            sclTrain,sclVal,sclTest,...
            XTrain,XValidation,XTest]=dataTrainMLP(X,As)

numObservations=length(X(:,1));
[idxTrain,idxValidation,idxTest] = trainingPartitions(numObservations,[0.7,0.15,0.15]);

%% Features
Cc=50;
b=X(:,1);
h=X(:,2);
fcu=X(:,3);
Pu=X(:,5);
Mx=X(:,8);
My=X(:,9);

Pnorm=abs(Pu)./(b.*h.*fcu);
Mxh=Mx./(b.*h.^2.*fcu);
Myb=My./(h.*b.^2.*fcu);

features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

%% Partition of data
XTrain = features(idxTrain,:);
XValidation = features(idxValidation,:);
XTest = features(idxTest,:);

sclTrain=(500./fcu(idxTrain,:))./(b(idxTrain,:).*h(idxTrain,:));
labelsTrain = As(idxTrain,:).*sclTrain;

sclVal=(500./fcu(idxValidation,:))./(b(idxValidation,:).*h(idxValidation,:));
labelsValidation = As(idxValidation,:).*sclVal;

sclTest=(500./fcu(idxTest,:))./(b(idxTest,:).*h(idxTest,:));
labelsTest = As(idxTest,:).*sclTest;

XTest = dlarray(XTest);
end

function [B]=MLR2(D,inter)
    n=length(D(:,1));
    p=length(D(1,:));
    if inter==1
        X=[ones(n,1),D(:,1:p-1)];
    elseif inter==0
        X=D(:,1:p-1);
    end
    Y=D(:,p);
    B=inv(X'*X)*X'*Y;
end
