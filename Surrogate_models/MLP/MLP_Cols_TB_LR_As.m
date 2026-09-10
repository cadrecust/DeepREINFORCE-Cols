clear all
clc
%% MLP for optimization design of rebar in Rectangular Concrete columns

doTraining = true;

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_10000.xlsx');

DR1=A.data;

n=length(DR1(:,1));
subsize=n;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

n=length(DR(:,1));

% Input features

X = DR(:,1:9);
As = DR(:,18);
As2 = [0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,11).*DR(:,14).^2.*pi/4,...
       0.5.*DR(:,10).*DR(:,13).^2.*pi/4 + 2.*DR(:,12).*DR(:,15).^2.*pi/4];

%% First (Top-Bottom) MLP
[AsTest,labelAs]=TrainMLPCols(X,As2(:,1),doTraining,'MLP_Cols_TB_10000');

nTest=size(AsTest);

lossTest = mse(AsTest,labelAs,DataFormat="BC");
disp('MSE on portion distribution of reinforcement')

disp(lossTest)

% Performance assessment - Per rebar boundary (Whole cross-section)

mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
for i=1:nTest

    Ytl(i,1)=labelAs(i,1);
    Yt(i,1)=sum(Ytl(i,1));
    
    Ypred(i,1)=AsTest(i,1);
    Yp(i,1)=Ypred(i,1);
    

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1)],"BC")];
end
YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

disp('R coefficient - Whole section')
disp(BT1(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line


figure(13)
subplot(1,2,1)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y (mm^2)$',interpreter='latex')
ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
title({strcat('True vs MLP ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);


%% Second (Left-Right) MLP
[AsTest,labelAs]=TrainMLPCols(X,As2(:,2),doTraining,'MLP_Cols_LR_10000');

nTest=size(AsTest);

lossTest = mse(AsTest,labelAs,DataFormat="BC");
disp('MSE on portion distribution of reinforcement')

disp(lossTest)

% Performance assessment - Per rebar boundary (Whole cross-section)

mre = [];
wc=0;
bc=0;
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:nTest

    Ytl(i,1)=labelAs(i,1);
    Yt(i,1)=sum(Ytl(i,1));
    
    Ypred(i,1)=AsTest(i,1);
    Yp(i,1)=Ypred(i,1);
    

    % R coefficient
    YAo2=[YAo2; dlarray([Ytl(i,1)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,1)],"BC")];
end
YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

disp('R coefficient - Whole section')
disp(BT2(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(13)
subplot(1,2,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y (mm^2)$',interpreter='latex')
ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
title({strcat('True vs MLP ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

%% Function appendix

function [AsTest,labelAs]=TrainMLPCols(X,As,doTraining,nameMLPmdl)

[labelsTrain,labelsValidation,labelsTest,...
    sclTrain,sclValidation,sclTest,...
    XTrain,XValidation,XTest]=dataTrainMLP(X,As);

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
    
    % Case 2 Decoder: Fully Connected Layer
    numClasses = 1;
    sz = [numHiddenFeatureMaps1 numClasses];
    numOut = numClasses;
    numIn = numHiddenFeatureMaps1;
    
    parameters.Decoder1.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Decoder1.b = initializeZeros([1,numOut]);
    
    %% Initialize training
    
    averageGrad = [];
    averageSqGrad = [];
    
    %numIterations = numEpochs;
    monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                      Info="Epoch", ...
                                      XLabel="Iteration");
    
    groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"])
    
    %% Specify training parameters
    nbatches=4;
    nTrain = size(XTrain,1);
    miniBatchSize=ceil(nTrain/nbatches);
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
    
    lossHistory = [];
    lossValidationHistory = [];

    validationFrequency = 10;
    itervalid=0;
    iteration = 0;
    epoch = 0;
    learningRate = initialLearnRate;

    trailingAvg = [];
    trailingAvgSq = [];
%    learningRate = initialLearnRate / sqrt(nbatches);
    while epoch < numEpochs && ~monitor.Stop
        epoch = epoch + 1;
        for j = 1:  nbatches
            iteration = iteration + 1;
            
            XTrain=dsTrain{j,1};
            TTrain=dsTrain{j,2};
            
            % Evaluate the model loss and gradients.
            [loss(epoch),gradients] = dlfeval(@modelLoss,parameters,XTrain,TTrain);
        
            % Update the network parameters using the Adam optimizer.
            [parameters,trailingAvg,trailingAvgSq] = adamupdate(parameters,gradients, ...
                trailingAvg,trailingAvgSq,iteration,learningRate);
        
            % Record the training loss and epoch.
            recordMetrics(monitor,iteration,TrainingLoss=loss(epoch));
            
            % Display the validation metrics.
            if iteration == 1 || mod(iteration,validationFrequency) == 0

                YValidation = modelMLP(parameters,XValidation);

                lossValidation(epoch) = mse(YValidation,TValidation,DataFormat="BC") ;
                % Record the validation loss.
                recordMetrics(monitor,iteration,ValidationLoss=lossValidation(epoch));
            end
        end
        
        idx=randperm(nbatches);
        dsTrain=dsTrain(idx,:);
    
        updateInfo(monitor,Epoch=(epoch+" of "+numEpochs));
        learningRate = initialLearnRate / (1+learnRateDecay*epoch);
        monitor.Progress = 100*(epoch/numEpochs);
    end
    
    save(nameMLPmdl,'parameters')

else
    paramMLP=load("MLP_Section_ColsRec3DSym_10000.mat");
end

%% Test
[AsTest,labelAs]=predictAs(parameters,XTest,labelsTest,sclTest);
end

function Y = modelMLP(parameters,X)
    
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = sigmoid(Z1);

    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = sigmoid(Z2);
    
    % Decoder layer 1
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    
    Y = Z3 ;
end
function y = sigmoid(x)
    % SIGMOID Compute the sigmoid function
    %   y = SIGMOID(x) returns the sigmoid of each element in x
    %   The sigmoid function is defined as: 1/(1+exp(-x))
    
    y = 1 ./ (1 + exp(-x));
end
function [loss, gradients] = modelLoss(parameters, XTrain,TTrain)
    
    %% 1. Forward pass through GNN
    Y = modelMLP(parameters,XTrain);

    %% Boundary Condition loss 
    avLossBC = mse(Y, TTrain, 'DataFormat','BC');
    lambdaU = 1; % Weighting factor for loss on B.C.s
    
    LossBC=lambdaU*avLossBC ;

    %% Sum of losses
    loss = LossBC;

    loss = dlarray(loss);
    
    %% Calculate gradients with respect to the learnable parameters.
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
    %TRAININGPARTITONS Random indices for splitting training data
    %   [idx1,...,idxN] = trainingPartitions(numObservations,splits) returns
    %   random vectors of indices to help split a data set with the specified
    %   number of observations, where SPLITS is a vector of length N of
    %   partition sizes that sum to one.
    %
    %   % Example: Get indices for 50%-50% training-test split of 500
    %   % observations.
    %   [idxTrain,idxTest] = trainingPartitions(500,[0.5 0.5])
    %
    %   % Example: Get indices for 80%-10%-10% training, validation, test split
    %   % of 500 observations. 
    %   [idxTrain,idxValidation,idxTest] = trainingPartitions(500,[0.8 0.1 0.1])
    %{
    arguments
        numObservations (1,1) {mustBePositive}
        splits {mustBeVector,mustBeInRange(splits,0,1,"exclusive"),mustSumToOne}
    end
    %}
    numPartitions = numel(splits);
    varargout = cell(1,numPartitions);
    
    idx = randperm(numObservations);
    
    idxEnd = 0;
    
    for i = 1:numPartitions-1
        idxStart = idxEnd + 1;
        idxEnd = idxStart + floor(splits(i)*numObservations) - 1;
    
        varargout{i} = idx(idxStart:idxEnd);
    end
    
    % Last partition.
    varargout{end} = idx(idxEnd+1:end);

end

function [labelsTrain,labelsValidation,labelsTest,...
            sclTrain,sclVal,sclTest,...
            XTrain,XValidation,XTest]=dataTrainMLP(X,As)

numObservations=length(X(:,1));
[idxTrain,idxValidation,idxTest] = trainingPartitions(numObservations,...
                                                    [0.7,0.15,0.15]);

%% Features
Cc=50;
b=X(:,1);
h=X(:,2);
fcu=X(:,3);
Pn=X(:,4);
Pu=X(:,5);
Mx=X(:,8);
My=X(:,9);

Pnorm=abs(Pu)./(b.*h.*fcu);
Mxh=Mx./(b.*h.^2.*fcu);
Myb=My./(h.*b.^2.*fcu);

features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];  %

%% Partition of data
% feature data
XTrain = features(idxTrain,:);
XValidation = features(idxValidation,:);
XTest = features(idxTest,:);

% target data

sclTrain=(500./fcu(idxTrain,:))./(b(idxTrain,:).*h(idxTrain,:));
labelsTrain = As(idxTrain,:).*sclTrain;

sclVal=(500./fcu(idxValidation,:))./(b(idxValidation,:).*h(idxValidation,:));
labelsValidation = As(idxValidation,:).*sclVal;

sclTest=(500./fcu(idxTest,:))./(b(idxTest,:).*h(idxTest,:));
labelsTest = As(idxTest,:).*sclTest;

% Convert to dlarray with BC format (B=batch, C=channels/features)

XTest = dlarray(XTest);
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