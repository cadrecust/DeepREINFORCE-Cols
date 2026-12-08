clear all
clc
%% PIGNN for optimization design of rebar in Rectangular Concrete columns

% Top-Bottom rebar 
% Note: Training this network is a computationally intensive task. To make 
% the example run quicker, this example skips the training step and loads 
% a pretrained network. To instead train the network, set the doTraining variable to true.

doTraining = true;

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_3000.xlsx');

nameClassMdl = 'XGBoost_ClassRebar_ColsRec3DSym_3Class_3000.json';
    
nameModelHAN='CPyRO_HANet_Cols_3000';
nameNheadsHAN='nHeads_CPyRO_HANet_Cols_3000';

DR1=A.data;

n=length(DR1(:,1));
subsize=n;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

X = DR(:,1:9);

%% Optimum total rebar area
AsoPlain = extractdata(predictAso(X,10));
j=0;
for i=1:length(DR(:,1))
    idxi=(i-1)*3+1:i*3;
    Aso(i,1)=sum(AsoPlain(idxi,1));
    if Aso(i,1)>0
        j=j+1;
        idxj=(j-1)*3+1:j*3;
        idxAsnonzeros(j,1)=i;
        AsoPlainGNN(idxj,1)=AsoPlain(idxi,1);
    end
end
DR=DR(idxAsnonzeros,:);

% Input features

X = DR(:,1:9);
realCaseRDP = DR(:,17);
n=size(X,1);

%% Input features for XGBoost Class Constructability-awareness

muX_CAXG=[488.8304586,...
        489.1319591,...
        189.9929884,...
        191.01809,...
        3000.902301,...
        1.106860493,...
        0.135363846,...
        0.135265244,...
        0.125941313,...
        0.049890163,...
        0.050449045,...
        0.4180172,...
        0.42301213];

sigqX_CAXG=[141.1970013,...
            141.0478877,...
            123.3755473,...
            123.5042091,...
            1934.225961,...
            0.51476088,...
            0.045632442,...
            0.045624957,...
            0.056390146,...
            0.040440429,...
            0.041303313,...
            0.304730409,...
            0.309842762].^2;

[nodesValuesGraphX,classRDP]=RebarClass_CA_ColsRec3DSym(X,AsoPlainGNN,...
    muX_CAXG,sigqX_CAXG,nameClassMdl);

%% Process data for training, validation and testing

nSubBatches=2;

classRebarTrain=1;
[dsTrain1,muYClasses1,sigsqYClasses1,XTestPIGNN1,TValidation1,XValidationPIGNN1,...
labelsTest1,AValidation1,ATest1,dataAsTest1,AsLabelTest1,adjacencyDataTrain1,...
muXClass1,sigXClass1]=preprocessClassData(DR,AsoPlainGNN,realCaseRDP,classRDP,...
nSubBatches,classRebarTrain);

classRebarTrain=2;
[dsTrain2,muYClasses2,sigsqYClasses2,XTestPIGNN2,TValidation2,XValidationPIGNN2,...
labelsTest2,AValidation2,ATest2,dataAsTest2,AsLabelTest2,adjacencyDataTrain2,...
muXClass2,sigXClass2]=preprocessClassData(DR,AsoPlainGNN,realCaseRDP,classRDP,...
nSubBatches,classRebarTrain);

classRebarTrain=3;
[dsTrain3,muYClasses3,sigsqYClasses3,XTestPIGNN3,TValidation3,XValidationPIGNN3,...
labelsTest3,AValidation3,ATest3,dataAsTest3,AsLabelTest3,adjacencyDataTrain3,...
muXClass3,sigXClass3]=preprocessClassData(DR,AsoPlainGNN,realCaseRDP,classRDP,...
nSubBatches,classRebarTrain);

%% Training
parameters = struct;
numHiddenFeatureMaps1 = 32;
numHiddenFeatureMaps2 = 32;
numInputFeatures = size(XTestPIGNN3,2);

% Node embedding / Fully connected layer
sz = [numInputFeatures numHiddenFeatureMaps1];
numOut = numHiddenFeatureMaps1;
numIn = numInputFeatures;

parameters.Embedding1.Weights = initializeGlorot(sz,numOut,numIn,"double");
parameters.Embedding1.b = initializeZeros([1,numOut]);

% Node embedding / Fully connected layer
sz = [numInputFeatures numHiddenFeatureMaps2];
numOut = numHiddenFeatureMaps2;
numIn = numInputFeatures;

parameters.Embedding2.Weights = initializeGlorot(sz,numOut,numIn,"double");
parameters.Embedding2.b = initializeZeros([1,numOut]);


% Node embedding / Fully connected layer
sz = [numInputFeatures numHiddenFeatureMaps1];
numOut = numHiddenFeatureMaps1;
numIn = numInputFeatures;

parameters.Embedding3.Weights = initializeGlorot(sz,numOut,numIn,"double");
parameters.Embedding3.b = initializeZeros([1,numOut]);

% Graph attention operation
numHeads=struct;
numHeads.attn1=4;
numHeads.attn2=4;
numHeads.attn3=4;

% Case 1 attention layer
sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
numOut = numHiddenFeatureMaps2;
numIn = numHiddenFeatureMaps2;

parameters.attn1.Weights.linearWeights = initializeGlorot(sz,numOut,numIn,'double');
parameters.attn1.Weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut,'double');

% Case 2 attention layer
sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
numOut = numHiddenFeatureMaps2;
numIn = numHiddenFeatureMaps2;

parameters.attn2.Weights.linearWeights = initializeGlorot(sz,numOut,numIn,'double');
parameters.attn2.Weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut,'double');

% Case 3 attention layer
sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
numOut = numHiddenFeatureMaps2;
numIn = numHiddenFeatureMaps2;

parameters.attn3.Weights.linearWeights = initializeGlorot(sz,numOut,numIn,'double');
parameters.attn3.Weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut,'double');

% Semantic Attention Parameters
hidden_dim_semantic = 32;  % Dimension for semantic attention space

parameters.SemanticAttention.WeightsClass{1} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
     hidden_dim_semantic, numHiddenFeatureMaps2, "double");
parameters.SemanticAttention.WeightsClass{2} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
     hidden_dim_semantic, numHiddenFeatureMaps2, "double");
parameters.SemanticAttention.WeightsClass{3} = initializeGlorot([numHiddenFeatureMaps2, hidden_dim_semantic], ...
     hidden_dim_semantic, numHiddenFeatureMaps2, "double");
parameters.SemanticAttention.SemanticQuery = initializeGlorot([hidden_dim_semantic, 1], ...
     1, hidden_dim_semantic, "double");

% Case 1 Decoder: Fully Connected Layer
sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
numOut = numHiddenFeatureMaps1;
numIn = numHiddenFeatureMaps2;

parameters.Decoder1.Weights = initializeGlorot(sz,numOut,numIn,"double");
parameters.Decoder1.b = initializeZeros([1,numOut]);

% Case 2 Decoder: Fully Connected Layer
numClasses = 1;
sz = [numHiddenFeatureMaps1 numClasses];
numOut = numClasses;
numIn = numHiddenFeatureMaps1;

parameters.Decoder2.Weights = initializeGlorot(sz,numOut,numIn,"double");
parameters.Decoder2.b = initializeZeros([1,numOut]);

%% Initialize training

averageGrad = [];
averageSqGrad = [];

%numIterations = numEpochs;
monitor = trainingProgressMonitor(Metrics=["TrainingLoss","ValidationLoss"], ...
                                  Info="Epoch", ...
                                  XLabel="Iteration");

groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"])

%% Specify training parameters

nbatches=nSubBatches*3; % multiply by 3 (because we have three types of
                        % rebar designs): class 1, class 2, class 3
numEpochs = floor(1200/nbatches);

warmUpEpochsMr = 20;
NrampUpEpochsMr = 60;
warmUpEpochsKxy = 60;
NrampUpEpochsKxy = 120;
fullMr=60;
fullKxy = 1200;

warmUpEpochs=[warmUpEpochsMr,warmUpEpochsKxy];
NrampUpEpochs=[NrampUpEpochsMr,NrampUpEpochsKxy];
fullEpochs=[fullMr,fullKxy];

initialLearnRate = 0.02;
learnRateDecay = 0.001;

%% Collect data from each class partition
dsTrainClasses=cell(1,3);
dsTrainClasses{1,1} = dsTrain1;
dsTrainClasses{1,2} = dsTrain2;
dsTrainClasses{1,3} = dsTrain3;

muYClasses=cell(1,3);
muYClasses{1,1} = muYClasses1;
muYClasses{1,2} = muYClasses2;
muYClasses{1,3} = muYClasses3;

sigsqYClasses=cell(1,3);
sigsqYClasses{1,1} = sigsqYClasses1;
sigsqYClasses{1,2} = sigsqYClasses2;
sigsqYClasses{1,3} = sigsqYClasses3;

XValidationPIGNN=cell(1,3);
XValidationPIGNN{1,1} = XValidationPIGNN1;
XValidationPIGNN{1,2} = XValidationPIGNN2;
XValidationPIGNN{1,3} = XValidationPIGNN3;

XTestPIGNN=cell(1,3);
XTestPIGNN{1,1} = XTestPIGNN1;
XTestPIGNN{1,2} = XTestPIGNN2;
XTestPIGNN{1,3} = XTestPIGNN3;

AValidation=cell(1,3);  
AValidation{1,1} = AValidation1;
AValidation{1,2} = AValidation2;
AValidation{1,3} = AValidation3;

TValidation=cell(1,3);  
TValidation{1,1} = TValidation1;
TValidation{1,2} = TValidation2;
TValidation{1,3} = TValidation3;

adjacencyDataTrainClass=cell(1,3);
adjacencyDataTrainClass{1,1} = adjacencyDataTrain1;
adjacencyDataTrainClass{1,2} = adjacencyDataTrain2;
adjacencyDataTrainClass{1,3} = adjacencyDataTrain3;

%% Start training

lossHistory = [];
lossValidationHistory = [];

validationFrequency = 10;
epoch = 0;
iteration=0;
learningRate = initialLearnRate;
itervalid=0;
% Pre-compute total number of batches across all classes
totalBatchesPerEpoch = nSubBatches * 3;  % All class-specific batches combined

% Create a mixed batch order at the start
batchOrder = [];
for classIdx = 1:3
    for batchIdx = 1:nSubBatches
        batchOrder = [batchOrder; classIdx, batchIdx];
    end
end

while epoch < numEpochs && ~monitor.Stop
    epoch = epoch + 1;
    
    % Shuffle batch order at the beginning of each epoch
    shuffleIdx = randperm(totalBatchesPerEpoch);
    batchOrder = batchOrder(shuffleIdx, :);
    
    for batchPos = 1:totalBatchesPerEpoch
        iteration = iteration + 1;
        
        % Get the class and batch index for this mixed batch
        k = batchOrder(batchPos, 1);           % Class index (1, 2, or 3)
        j = batchOrder(batchPos, 2);           % Batch index within class
        
        % Retrieve the corresponding data
        dsTrain = dsTrainClasses{1, k};
        muY = muYClasses{1, k};
        sigsqY = sigsqYClasses{1, k};
        adjacencyDataTrain = adjacencyDataTrainClass{1, k};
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
        
        % Evaluate the model loss and gradients
        [loss,gradients] = dlfeval(@modelLoss2fc1HGAT2fc,parameters,...
                XBCTrain,ATrain,TTrain,XTrainPIGNN,pdeCoeffsTrain,numHeads,...
                classRebarTrain,iteration,warmUpEpochs,NrampUpEpochs,fullEpochs);
            
        lossHistory(iteration,1) = loss;

        % Update the network parameters using adamupdate
        [parameters, averageGrad, averageSqGrad] = ...
            adamupdate(parameters, gradients, averageGrad, ...
                       averageSqGrad, iteration, learningRate);
        
        % Update the training progress monitor
        recordMetrics(monitor, iteration, TrainingLoss=loss);
        updateInfo(monitor, Epoch=epoch + " of " + numEpochs);
        
        % Display the validation metrics
        if iteration == 1 || mod(iteration, validationFrequency) == 0
            itervalid = itervalid + 1;
            
            % Validate on all three classes (average validation loss)
            valLossTotal = 0;
            valCount = 0;
            for valClass = 1:3
                if ~isempty(XValidationPIGNN{1, valClass}) && ...
                   ~isempty(AValidation{1, valClass}) && ...
                   ~isempty(TValidation{1, valClass})
                    
                    YValidation = model1FC1GAT1FC(parameters, XValidationPIGNN{1, valClass}, ...
                        AValidation{1, valClass}, numHeads, false, valClass);
                    
                    valLoss = mse(YValidation, TValidation{1, valClass}, DataFormat="BC");
                    valLossTotal = valLossTotal + valLoss;
                    valCount = valCount + 1;
                end
            end
            
            if valCount > 0
                lossValidationHistory(itervalid,1) = valLossTotal / valCount;
                recordMetrics(monitor, iteration, ValidationLoss=lossValidationHistory(itervalid));
            end
        end
        
        % Update learning rate
        learningRate = initialLearnRate / (1 + learnRateDecay * iteration / totalBatchesPerEpoch);
        
        monitor.Progress = 100 * epoch / numEpochs;
    end
    
    % Optional: Shuffle individual class batches after each epoch
    for k = 1:3
        if ~isempty(dsTrainClasses{1, k})
            idx = randperm(nSubBatches);
            dsTrainClasses{1, k} = dsTrainClasses{1, k}(idx, :);
        end
    end
end
save(nameModelHAN,"parameters")
save(nameNheadsHAN,'numHeads')

%% Test
if doTraining
    classRebarTrain=1;
    YTest1 = model1FC1GAT1FC(parameters,XTestPIGNN1,ATest1,numHeads,false,classRebarTrain);
    classRebarTrain=2;
    YTest2 = model1FC1GAT1FC(parameters,XTestPIGNN2,ATest2,numHeads,false,classRebarTrain);
    classRebarTrain=3;
    YTest3 = model1FC1GAT1FC(parameters,XTestPIGNN3,ATest3,numHeads,false,classRebarTrain);

    YTest = [YTest1;
             YTest2;
             YTest3];
else
    YTest1 = model1FC1GAT1FC(paramGNN.pignn,XTestPIGNN1,ATest1,...
                            nheadsparamnGNN.numHeads,false,classRebarModel);

    YTest2 = model1FC1GAT1FC(paramGNN.pignn,XTestPIGNN1,ATest1,...
                            nheadsparamnGNN.numHeads,false,classRebarModel);
    
    YTest3 = model1FC1GAT1FC(paramGNN.pignn,XTestPIGNN1,ATest1,...
                            nheadsparamnGNN.numHeads,false,classRebarModel);
    
    YTest = [YTest1;
             YTest2;
             YTest3];
end
labelsTest = [labelsTest1;
              labelsTest2;
              labelsTest3];

nGraphsTest=size(labelsTest,1)/3;
ntest=nGraphsTest;
dataAsTest=[dataAsTest1';
            dataAsTest2';
            dataAsTest3'];

AsLabelTest=[AsLabelTest1;AsLabelTest2;AsLabelTest3];


lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE on portion distribution of reinforcement')

disp(lossTest)
% Denormalize targets and outputs
for i=1:ntest
    i1=(i-1)*3+1;
    i2=(i)*3;

    YTest(i1:i2,1) = YTest(i1:i2,1).*dataAsTest(i,1);
    
    labelsTest(i1:i2,1) = labelsTest(i1:i2,1).*AsLabelTest(i,1);
end

%% Performance assessment - Per rebar group
numNodesGNN=3;
mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
YAo3=dlarray([]);
Ypvt3=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    Aopt1=sum([Ytl(i,1)]);
    Apred1=sum(Ypred(i,1));

    Aopt2=sum([Ytl(i,2)]);
    Apred2=sum(Ypred(i,2));

    Aopt3=sum([Ytl(i,3)]);
    Apred3=sum(Ypred(i,3));

    % Mean Relative Error
    if Aopt1>0
        MRE1=abs(Aopt1-Apred1)/Aopt1;
    else
        if Apred1>0
            MRE1=1;
        else
            MRE1=0;
        end
    end
    if Aopt2>0
        MRE2=abs(Aopt2-Apred2)/Aopt2;
    else
        if Apred2>0
            MRE2=1;
        else
            MRE2=0;
        end
    end
    if Aopt3>0
        MRE3=abs(Aopt3-Apred3)/Aopt3;

    else
        if Apred3>0
            MRE3=1;
        else
            MRE3=0;
        end
    end
    if isdlarray([MRE1,MRE2,MRE3])
        MREc = extractdata([MRE1,MRE2,MRE3]);
    else
        MREc = [MRE1,MRE2,MRE3];
    end
    % MRE
    mre=[mre; MREc'];
    for j=1:3
        if MREc(j)<0.15
            wc=wc+1;
        else
            bc=bc+1;
        end
    end
    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,2)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,2)],"BC")];

    YAo3=[YAo3; dlarray([Ytl(i,3)],"BC")];
    Ypvt3=[Ypvt3; dlarray([Ypred(i,3)],"BC")];
end
MRE=sum(mre)/(3*ntest);
disp('MRE')
disp(MRE)

lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE')
disp(lossTest)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

if BT2(1)>1
    BT2(1)=1/BT2(1);
end

YAo3=extractdata(YAo3);
Ypvt3=extractdata(Ypvt3);
[BT3]=MLR2([[YAo3],[Ypvt3]],0);
YPT3=BT3(1).*[YAo3];

if BT3(1)>1
    BT3(1)=1/BT3(1);
end

disp('R coefficient - Corner rebars')
disp(BT1(1))

disp('R coefficient - Top - bottom rebars')
disp(BT2(1))

disp('R coefficient - Left - right rebars')
disp(BT3(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(9)
subplot(1,3,1)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Corners'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);


figure(9)
subplot(1,3,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(9)
subplot(1,3,3)
plot([0;YAo3],[0;Ypvt3],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo3],[0;YAo3],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo3],[0;YPT3],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT3(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])
Accuracy = wc / (3*ntest);
disp('Accuracy')
disp(Accuracy)


%% Performance assessment - Per rebar boundary (top/bottom - left/right)
% Option 1
mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = Ytl(i,1) + Ytl(i,2) ;
    Apred1 = Ypred(i,1) + Ypred(i,2);

    % Left / right
    Aopt2=sum([Ytl(i,3)]);
    Apred2=sum(Ypred(i,3));

    % Mean Relative Error
    if Aopt1>0
        MRE1=abs(Aopt1-Apred1)/Aopt1;
    else
        if Apred1>0
            MRE1=1;
        else
            MRE1=0;
        end
    end
    if Aopt2>0
        MRE2=abs(Aopt2-Apred2)/Aopt2;
    else
        if Apred2>0
            MRE2=1;
        else
            MRE2=0;
        end
    end
    MREc = extractdata([MRE1,MRE2]);

    % MRE
    mre=[mre; MREc'];
    for j=1:2
        if MREc(j)<0.15
            wc=wc+1;
        else
            bc=bc+1;
        end
    end
    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1) + Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1) + Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,3)],"BC")];
end
MRE=sum(mre)/(2*ntest);
disp('MRE')
disp(MRE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

if BT2(1)>1
    BT2(1)=1/BT2(1);
end

disp('R coefficient - Top/Bottom rebars')
disp(BT1(1))

disp('R coefficient - Left/Right rebars')
disp(BT2(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(10)
subplot(1,2,1)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(10)
subplot(1,2,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

Accuracy = wc / (2*ntest);
disp('Accuracy')
disp(Accuracy)


% Option 2: corners are added to left and right
mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = Ytl(i,2) ;
    Apred1 = Ypred(i,2);

    % Left / right
    Aopt2=Ytl(i,1) + Ytl(i,3);
    Apred2=Ypred(i,1) + Ypred(i,3);

    % Mean Relative Error
    if Aopt1>0
        MRE1=abs(Aopt1-Apred1)/Aopt1;
    else
        if Apred1>0
            MRE1=1;
        else
            MRE1=0;
        end
    end
    if Aopt2>0
        MRE2=abs(Aopt2-Apred2)/Aopt2;
    else
        if Apred2>0
            MRE2=1;
        else
            MRE2=0;
        end
    end
    MREc = extractdata([MRE1,MRE2]);

    % MRE
    mre=[mre; MREc'];
    for j=1:2
        if MREc(j)<0.15
            wc=wc+1;
        else
            bc=bc+1;
        end
    end
    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,1) + Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,1) + Ypred(i,3)],"BC")];
end
MRE=sum(mre)/(2*ntest);
disp('MRE')
disp(MRE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

if BT2(1)>1
    BT2(1)=1/BT2(1);
end

disp('R coefficient - Top/Bottom rebars')
disp(BT1(1))

disp('R coefficient - Left/Right rebars')
disp(BT2(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(12)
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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(12)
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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

Accuracy = wc / (2*ntest);
disp('Accuracy')
disp(Accuracy)


% Option 3: corners are added to BOTH to the top and bottom as well as to
% the left and right
mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*3+1;
    i2=(i)*3;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = 0.5*Ytl(i,1) + Ytl(i,2) ;
    Apred1 = 0.5*Ypred(i,1) + Ypred(i,2);

    % Left / right
    Aopt2=0.5*Ytl(i,1) + Ytl(i,3);
    Apred2=0.5*Ypred(i,1) + Ypred(i,3);

    % Mean Relative Error
    if Aopt1>0
        MRE1=abs(Aopt1-Apred1)/Aopt1;
    else
        if Apred1>0
            MRE1=1;
        else
            MRE1=0;
        end
    end
    if Aopt2>0
        MRE2=abs(Aopt2-Apred2)/Aopt2;
    else
        if Apred2>0
            MRE2=1;
        else
            MRE2=0;
        end
    end
    MREc = extractdata([MRE1,MRE2]);

    % MRE
    mre=[mre; MREc'];
    for j=1:2
        if MREc(j)<0.15
            wc=wc+1;
        else
            bc=bc+1;
        end
    end
    % R coefficient
    YAo1=[YAo1; dlarray([0.5*Ytl(i,1) + Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([0.5*Ypred(i,1) + Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([0.5*Ytl(i,1) + Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([0.5*Ypred(i,1) + Ypred(i,3)],"BC")];
end
MRE=sum(mre)/(2*ntest);
disp('MRE')
disp(MRE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

if BT2(1)>1
    BT2(1)=1/BT2(1);
end

disp('R coefficient - Top/Bottom rebars')
disp(BT1(1))

disp('R coefficient - Left/Right rebars')
disp(BT2(1))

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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

Accuracy = wc / (2*ntest);
disp('Accuracy')
disp(Accuracy)

%% Performance assessment - Per rebar boundary (Whole cross-section)

mre = [];
wc=0;
bc=0;
YAo1=dlarray([]);
Ypvt1=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Section
    Aopt1 = Ytl(i,1) + Ytl(i,2) + Ytl(i,3);
    Apred1 = Ypred(i,1) + Ypred(i,2) + Ypred(i,3);

    % Mean Relative Error
    if Aopt1>0
        MRE1=abs(Aopt1-Apred1)/Aopt1;
    else
        if Apred1>0
            MRE1=1;
        else
            MRE1=0;
        end
    end
    MREc = extractdata([MRE1]);

    % MRE
    mre=[mre; MREc'];
    for j=1:1
        if MREc(j)<0.15
            wc=wc+1;
        else
            bc=bc+1;
        end
    end
    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1) + Ytl(i,2) + Ytl(i,3)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1) + Ypred(i,2) + Ypred(i,3)],"BC")];
end
MRE=sum(mre)/(ntest);
disp('MRE')
disp(MRE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

disp('R coefficient - Whole section')
disp(BT1(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(11)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Whole section'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

Accuracy = wc / (ntest);
disp('Accuracy')
disp(Accuracy)

%% Function appendix

function [features] = preprocessDataXBC(XBCData,NBC)

    features = [];
    
    for i = 1:size(XBCData, 3)
        % Extract unpadded data.
        
        X = XBCData(1:NBC,1:NBC,i);
    
        % Extract feature vector from diagonal of Coulomb matrix.
        X = diag(X);
    
        % Append extracted data.
        features = [features; X];
    end

end

function [adjacency,features,labels] = preprocessData(adjacencyData,...
                                                        XData,YData)
    
    [adjacency, features] = preprocessPredictors(adjacencyData,XData);
    labels = [];
    
    % Convert labels to categorical.
    for i = 1:size(adjacencyData,3)
        % Extract and append unpadded data.
        T = YData(i,:);
        labels = [labels; T'];
    end
    
end

function [adjacency,features] = preprocessPredictors(adjacencyData,XData)

    adjacency = sparse([]);
    features = [];
    numNodes=size(XData,1);
    numFeatures=size(XData,2);
    for i = 1:size(adjacencyData, 3)
        
        A = adjacencyData(1:numNodes,1:numNodes,i);
        X = XData(1:numNodes,1:numFeatures,i);
    
        % Append extracted data.
        adjacency = blkdiag(adjacency,A);
        features = [features; X];
    end
end

function [adjacency,features] = preprocessDataAsPlainGNN(adjacencyData,...
                                                        XData)
    
    [adjacency, features] = preprocessPredictorsAsPlainGNN(adjacencyData,XData);
    
end

function [adjacency,features] = preprocessPredictorsAsPlainGNN(adjacencyData,XData)

    adjacency = sparse([]);
    features = [];
    numNodes=size(XData,1);
    numFeatures=size(XData,2);
    for i = 1:size(adjacencyData, 3)
        
        A = adjacencyData(1:numNodes,1:numNodes,i);
        X = XData(1:numNodes,1:numFeatures,i);
    
        % Append extracted data.
        adjacency = blkdiag(adjacency,A);
        features = [features; X];
    end

end


function Z = SelectiveDropout(X, Probability, training, NodeSignal)
    % Selective Dropout that combines two patterns per group based on probability
    %
    % Inputs:
    %   X: Input data of size N x 1
    %   Probability: Probability of using the alternate pattern
    %   training: Boolean flag indicating training mode
    %   NodeSignalOriginal: Pattern for most groups (e.g., [1,1,1])
    %   NodeSignalAlternate: Pattern for selected groups (e.g., [1,0,1])
    %
    % Output:
    %   Z: Output with selective dropout applied

    if training
        NodeSignalOriginal = [1,1,1];
        numNodes = 3;
        N = size(X,1);
        groupSize = N / numNodes;
        
        % Reshape X to groupSize x numNodes for easier processing
        %X_reshaped = reshape(X, groupSize, numNodes)
        
        % Generate random decision per node: 1 = use alternate pattern, 0 = use original
        useAlternate = rand(1, groupSize)' < Probability ;
        idxAlternate = find(useAlternate) ;
        % Create the mask for each node based on the decision
        % Initialize with original pattern repeated for all nodes
        nodeMask = repmat(NodeSignalOriginal, groupSize,1) ;
        
        % Replace rpws where useAlternate is true with alternating pattern
        nodeMask(idxAlternate, :) = nodeMask(idxAlternate, :) .*NodeSignal ;
        
        
        % Expand nodeMask to match the original feature size
        % Each node's mask is repeated groupSize times
        
        expandedMask = reshape(nodeMask', [], 1);        
        % Apply dropout scaling
        % Calculate expected keep probability
        alternateKeepProb = mean(NodeSignal);
        expectedKeepProb = (1 - Probability) + Probability * alternateKeepProb ;
        
        if expectedKeepProb > 0
            scale = 1 / expectedKeepProb;
        else
            scale = 0;
        end
        
        % Reshape X back if needed and apply mask
        Z = X .* expandedMask(:) * scale;
        
    else
        % During testing: use original pattern or no dropout?
        % Typically, use original pattern without dropout scaling
        Z = X;
    end
end

function Z = dropout(X,Probability,training)
    % During training: apply dropout with scaling
    if training
        % Generate dropout mask
        dropoutMask = (rand(size(X), 'like', X) > Probability);
        % Scale remaining activations
        scale = 1 / (1 - Probability);
        Z = X * scale .* dropoutMask;
    else
        Z = X;
    end
end

function Y = model1FC1GAT1FC(parameters,X,A,numHeads,training,classRDP)
    
    if classRDP==1
        nodesignal=[1,1,0];

        Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
        Z1 = elu(Z1);
        Z1 = SelectiveDropout(Z1,0.5,true,nodesignal);

        weights1 = parameters.attn1.Weights;
        numHeadsAttention1 = numHeads.attn1;
        
        [Z21,~] = graphAttention(Z1,A,weights1,numHeadsAttention1,"cat");
        Z21  = elu(Z21) + Z1;
        
        Z22 = zeros(size(Z21),"like",Z21);
        Z23 = zeros(size(Z21),"like",Z21);
    elseif classRDP==2
        nodesignal=[1,0,1];
        Z1 = X * parameters.Embedding2.Weights + parameters.Embedding2.b;
        Z1 = elu(Z1);
        Z1 = SelectiveDropout(Z1,0.5,true,nodesignal);

        weights2 = parameters.attn2.Weights;
        numHeadsAttention2 = numHeads.attn2;
        
        [Z22,~] = graphAttention(Z1,A,weights2,numHeadsAttention2,"cat");
        Z22  = elu(Z22) + Z1;

        Z21 = zeros(size(Z22),"like",Z22);
        Z23 = zeros(size(Z22),"like",Z22);
    elseif classRDP==3
        nodesignal=[1,1,1];
        Z1 = X * parameters.Embedding3.Weights + parameters.Embedding3.b;
        Z1 = elu(Z1);
        Z1 = SelectiveDropout(Z1,0.5,true,nodesignal);

        weights3 = parameters.attn3.Weights;
        numHeadsAttention3 = numHeads.attn3;
        
        [Z23,~] = graphAttention(Z1,A,weights3,numHeadsAttention3,"cat");
        Z23  = elu(Z23) + Z1;
        
        Z21 = zeros(size(Z23),"like",Z23);
        Z22 = zeros(size(Z23),"like",Z23);
    end

    % Semantic attention
    % Learn to weight the three GAT outputs
    [Z2, semantic_weights] = semanticAttentionHAN([Z21, Z22, Z23], ...
        parameters.SemanticAttention, training);
    Z2 = elu(Z2);
    Z2 = SelectiveDropout(Z2,0.5,true,nodesignal);

    % Decoder layer 1
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z3);
    Z4 = SelectiveDropout(Z4,0.5,true,nodesignal);

    % Decoder layer 2
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Z5 = elu(Z5);
    Z5 = SelectiveDropout(Z5, 0.5, true, nodesignal);

    Y = decompSoftmax(Z5) ;
end

function [aggregated_features, attention_weights] = semanticAttentionHAN(class_features, params, training)
    % HAN-style semantic attention - With proper data formats
    % class_features: [N × 3*D] concatenated features from 3 GATs
    
    N = size(class_features, 1);
    D = size(class_features, 2) / 3;
    hidden_dim = size(params.WeightsClass{1}, 2);
    
    % Step 1: Reshape to [N, 3, D] - maintain 'BC' format
    class_features_3d = reshape(class_features, N, 3, D);
    % class_features_3d is [N, 3, D] with format 'BCU' (B=batch, C=class, U=feature)
    
    % Step 2: Transform all classes using pagemtimes
    % Reshape to [N, D, 3] for pagemtimes
    class_features_perm = permute(class_features_3d, [1, 3, 2]);  % [N, D, 3]
    
    % Create weight tensor: [D, hidden_dim, 3]
    W_tensor = cat(3, params.WeightsClass{1}, params.WeightsClass{2}, params.WeightsClass{3});
    % W_tensor is [D, hidden_dim, 3]
    
    % Use pagemtimes: [N, D, 3] * [D, hidden_dim, 3] -> [N, hidden_dim, 3]
    transformed = pagemtimes(class_features_perm, W_tensor);
    % Step 3: Compute attention scores using pagemtimes
    query_reshaped = reshape(params.SemanticQuery, hidden_dim, 1, 1);  % [hidden_dim, 1, 1]
    
    % pagemtimes: [N, 3, hidden_dim] * [hidden_dim, 1, 1] = [N, 3, 1]
    attention_scores_3d = pagemtimes(transformed, query_reshaped);
    attention_scores = reshape(attention_scores_3d, N, 3);  % [N, 3]
    
    % Step 4: Temperature scaling and softmax
    %attention_scores_scaled = attention_scores / params.Temperature;
    attention_weights = softmax(attention_scores,DataFormat = "BC");
    
    % Step 5: Dropout
    
    attention_weights = dropout(attention_weights,0.1,training);
    
    % Step 6: Weighted combination
    attention_weights_expanded = reshape(attention_weights, N, 3, 1);
    attention_weights_expanded = dlarray(attention_weights_expanded);
    
    aggregated_features = sum(class_features_3d .* attention_weights_expanded, 2);
    aggregated_features = reshape(aggregated_features, N, D);
    
end

function Y=decompSoftmax(x)
    
    % 1. Reshape to 3 x (N/3)   →  each column becomes one group of 3 elements
    X = reshape(x, 3, []);        
    
    % 3. Apply softmax → it will be applied independently to each column
    Y = softmax(X,DataFormat="CB"); % softmax works along the 'C' dimension
    
    % 4. Reshape back to original column vector shape
    Y = reshape(Y, [], 1);           
end

function y = elu(x)

y = max(0, x) + (exp(min(0, x)) -1);

end

function Y = GNNAsModel2FC1GAT2FC(parameters,X,A,numHeads)
    
    Z1= X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = elu(Z1) ;
    
    Z2= Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = elu(Z2) ;

    weights1 = parameters.attn1.Weights;
    numHeadsAttention1 = numHeads.attn1;
    
    [Z3,~] = graphAttention(Z2,A,weights1,numHeadsAttention1,"cat");
    Z3  = relu(Z3) ;
    
    Z4= Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = relu(Z4) ;

    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = Z5 ;
end

function [loss, gradients] = modelLoss2fc1HGAT2fc(parameters, ...
    XBCTrain,A, TTrain, XTrain, pdeCoeffs, numHeads, classRDP, epoch, ...
    warmUpEpochs,NrampUpEpochs,fullEpochs)
    
    %% 1. Forward pass through GNN
    U_norm = model1FC1GAT1FC(parameters,XTrain,A,numHeads, true, classRDP);
    
    Es=200e3 ;
    ecu=0.0035;
    Cc=50;
    dvs=10;
    minSep = 25 ;
    nmodels=size(pdeCoeffs,2);
    
    %% Denormalize once (for physics)
    U_denorm = U_norm ;
    lossFxFy = dlarray(zeros(nmodels,1));
    avLossPhysics = 0;
    LossMRatio = 0 ;
    for nm = 1: nmodels
        idx = (nm-1)*3 + (1:3);
        Xnm=XBCTrain([(nm-1)*2+1:(nm-1)*2+2]',1); % X used for differentiation
        
        M11=pdeCoeffs(1,nm);
        M21=pdeCoeffs(2,nm);
        L=pdeCoeffs(3,nm);
        EI=pdeCoeffs(4,nm);
        
        Mx = M11 - (2 * M11)/L.* Xnm ;
        My = M21 - (2 * M21)/L.* Xnm ;
        
        b=pdeCoeffs(5,nm);
        h=pdeCoeffs(6,nm);
        fcu=pdeCoeffs(7,nm);
        Pu=-pdeCoeffs(8,nm);
        Aso = pdeCoeffs(9,nm);

        U_denorm(idx,1) = (U_norm(idx,1)).*Aso;

        %% ISR
        bp = b-2*Cc-2*dvs;
        hp = h-2*Cc-2*dvs;

        % Corners
        AsC=(U_denorm((nm-1)*3+1,1));
        tw0=(AsC/4).^0.5;

        asb0 = (tw0.^2).*2 ;
        ast0 = 2.* asb0;

        % Top bottom
        AsTB=(U_denorm((nm-1)*3+2,1))*0.5;
        tw1=(AsTB)/(bp-2*minSep);
        
        asb1 = tw1 .* bp ;
        ast1 = 2.* asb1;

        % Left right
        AsLR=(U_denorm((nm-1)*3+3,1))*0.5;
        tw2=(AsLR)/(hp-2*minSep);

        asb2 = tw2 .* hp ;
        ast2 = 2.*asb2;
        
        % Total area
        Asx = AsC*0.5 + AsTB*2;
        Asy = AsC*0.5 + AsLR*2;

        %% Compute neural axis for each collocation point (cross-section)
        %% XD
        [yi1]=distrColRecISRtDLarray(h,Cc,tw1,minSep);
        
        di1 = 0.5 * h - yi1 ;
        
        f11= (asb1+asb0) .* di1(1) + ...
             ast2 .* di1(2) + ...
             ast2 .* di1(3) + ...
             ast2 .* di1(4) + ...
             ast2 .* di1(5) + ...
             (asb1+asb0) .* di1(6) ;

        f21 = Pu - Es * ecu * (ast0 + ast1 + ast2); 
        f31 = (0.45 .* b .* fcu) ;
        root1 = sqrt( f21.^2 + 4 .* f31 .*Es.*ecu.*f11);
        s1  =  (f21 + root1 ) ./ (2 .* f31) ;
        
        % Bending resistance
        % Lever arm to mid section
        yfr1 = [-(0.5 .* h - 0.5 .* s1) ;
                - yi1 ] ;

        % Resistant force constributions of concrete in compression and
        % steel
        Fr1 = [-f31 .* s1 ;
               Es * ecu.*(di1./s1 - 1).*[ (asb1+asb0);ast2;ast2;ast2;ast2;(asb1+asb0)]] ;

        Mr1 = sum(Fr1 .* yfr1); 
        Mxratio = (M11/Mr1) ;
        
        %% YD
        [yi2]=distrColRecISRtDLarray(b,Cc,tw2,minSep);
        
        di2 = 0.5 * b - yi2 ;
        
        f12= (asb2+asb0) .* di2(1) + ...
             ast1 .* di2(2) + ...
             ast1 .* di2(3) +...
             ast1 .* di2(4) + ...
             ast1 .* di2(5) + ...
             (asb2+asb0) .* di2(6);
        
        f22 = Pu - Es * ecu * (ast0 + ast1 + ast2); 
        f32 = (0.45 .* h .* fcu) ;
        root2 = sqrt( f22.^2 + 4 .* f32 .*Es.*ecu.*f12);
        s2  =  (f22 + root2 ) ./ (2 .* f32) ;

        % Bending resistance
        yfr2 = [-(0.5 .* b - 0.5 .* s2) ;
                - yi2 ] ;
        
        Fr2 = [-f32 .* s2 ;
              Es * ecu.*(di2./s2 - 1).*[ (asb2+asb0);ast1;ast1;ast1;ast1;(asb2+asb0) ]] ;
        
        Mr2 = sum(Fr2 .* yfr2);
        
        Myratio = (M21/Mr2) ;
        
        %% Compute curvature for each collocation point (cross-section)
        %% XD
        K1 = ecu/s1 ;
        
        Kx = K1 - (2 * K1)/(L) .* Xnm ;

        % Compute curvature function.
        EIKx=EI.*Kx;
        
        % First derivative
        EIKXx = dlgradient(sum(EIKx,"all"),Xnm,EnableHigherDerivatives=true) ;
        MXx = dlgradient(sum(Mx,"all"),Xnm,EnableHigherDerivatives=true) ;
        
        % Enforce PDE. Calculate lossF.
        resx = EIKXx - MXx;
        zeroTarget = zeros(size(resx),"like",resx);
        lossFx = mse(resx,zeroTarget,DataFormat="CB") ;
        
        %% YD
        K2 = ecu/s2 ;
        Ky = K2 - 2 * K2 / (L) .* Xnm ;

        % Compute curvature function.
        EIKy=EI.*Ky;
        
        % First derivative
        EIKYx = dlgradient(sum(EIKy,"all"),Xnm,EnableHigherDerivatives=true) ;
        MYx = dlgradient(sum(My,"all"),Xnm,EnableHigherDerivatives=true) ;

        % First derivativeuse
        % Enforce PDE. Calculate lossF.
        resy = EIKYx - MYx;
        zeroTarget = zeros(size(resy),"like",resy);
        lossFy = mse(resy,zeroTarget,DataFormat="CB");
        
        lossFxFy(nm) = lossFx + lossFy ; % used for normalization when 
                                            % targets are normalized
        %% Physics loss
        avLossPhysics = avLossPhysics + lossFx/nmodels + lossFy/nmodels ;
        
        % Breler's formula (Load contour method)
        Mxyratio = (Mxratio + Myratio) ;
        
        MxyTarget = zeros(size(Mxyratio),"like",Mxyratio);

        lossMxyrMSE = mse(Mxyratio,MxyTarget);
        %{
        % First derivative
        Mrxx = dlgradient(sum(Mxyratio,"all"),Asx,EnableHigherDerivatives=true) ;
        Mrxy = dlgradient(sum(Mxyratio,"all"),Asy,EnableHigherDerivatives=true) ;
        
        lossMxyrxMSE = mse(Mrxx,MxyTarget,DataFormat="CB");
        lossMxyryMSE = mse(Mrxy,MxyTarget,DataFormat="CB");
        %}
        LossMRatio = LossMRatio + lossMxyrMSE/nmodels ;
    end
    
    %% Boundary Condition loss 
    avLossBC = mse(U_norm, TTrain, 'DataFormat','BC');
    lambdaU = 1; % Weighting factor for loss on B.C.s
    
    LossBC=lambdaU*avLossBC ;
    
    %% Sum of losses
    
    %% Physics loss
    maxLossPhysics = max(lossFxFy);
    warmUpEpochsMr=warmUpEpochs(1);
    warmUpEpochsKxy=warmUpEpochs(2);
    fullEpochsMr = fullEpochs(1);
    fullEpochsKxy = fullEpochs(2);
    
    NrampUpEpochsMr=NrampUpEpochs(1);
    NrampUpEpochsKxy=NrampUpEpochs(2);

    % Combine the losses. Use a weighted linear combination 
    % of loss (lossF and lossU) terms.
    
    if epoch<warmUpEpochsMr

        loss = LossBC ;
    end

    if all([epoch>=warmUpEpochsKxy,epoch<NrampUpEpochsKxy])
        lambdaF = (0.005/maxLossPhysics)/(NrampUpEpochsKxy-warmUpEpochsKxy)*...
                    (epoch-warmUpEpochsKxy); % Weighting factor for Loss on Physics
        
        LossPhysics = lambdaF * avLossPhysics ;
        loss = LossBC + LossPhysics ;
    end
    
    if all([epoch>=warmUpEpochsMr,epoch<NrampUpEpochsMr])
        lambdaM = 0.00001-0.00001/(NrampUpEpochsMr-warmUpEpochsMr)*...
                    (epoch-warmUpEpochsMr);
        
        LossMRatio = lambdaM * LossMRatio ;
        loss = LossBC + LossMRatio;
    end
    
    if all([epoch>=NrampUpEpochsKxy,epoch<fullEpochsKxy])
        lambdaF = 0.005/maxLossPhysics; % Weighting factor for Loss on Physics

        LossPhysics = lambdaF * avLossPhysics ;
        loss = LossBC + LossPhysics ;
    end
    
    if all([epoch>=NrampUpEpochsMr,epoch<fullEpochsMr])
        lambdaM = 0.0;
        
        LossMRatio = lambdaM * LossMRatio ;
        loss = LossBC + LossMRatio;
    end
    
    if epoch>=fullEpochsKxy
        loss = LossBC ;
    end
    
    if all([epoch>=fullEpochsMr,epoch<warmUpEpochsKxy])
        loss = LossBC ;
    end
    
    
    %% Sum of losses
    % loss = LossBC + LossMRatio + LossPhysics;
    
    loss = dlarray(loss);
    
    %% Calculate gradients with respect to the learnable parameters.
    gradients = dlgradient(loss, parameters);

end

function [distrRebar]=distrColRecISRtDLarray(h,hrec,t,minSep)
    nISR=4;
	dvs=10;
	hp=h-2*hrec-2*dvs;
    
    dLt2 = (hp-2*minSep)/nISR;

    distrRebar=dlarray([-0.5*hp + 0.5*t;
                        -0.5*hp + 0.5*t + minSep + dLt2*(0) + dLt2*0.5; ...
                        -0.5*hp + 0.5*t + minSep + dLt2*(1) + dLt2*0.5; ...
                        -0.5*hp + 0.5*t + minSep + dLt2*(2) + dLt2*0.5; ...
                        -0.5*hp + 0.5*t + minSep + dLt2*(3) + dLt2*0.5; ...
                        0.5*hp - 0.5*t]);
    
end

function [outputFeatures,normAttentionCoeff] = graphAttention(inputFeatures,adjacency,weights,numHeads,aggregation)

% Split weights with respect to the number of heads and reshape the matrix to a 3-D array
szFeatureMaps = size(weights.linearWeights);
numOutputFeatureMapsPerHead = szFeatureMaps(2)/numHeads;
linearWeights = reshape(weights.linearWeights,[szFeatureMaps(1), numOutputFeatureMapsPerHead, numHeads]);
attentionWeights = reshape(weights.attentionWeights,[numOutputFeatureMapsPerHead, 2, numHeads]);

% Compute linear transformations of input features
value = pagemtimes(inputFeatures,linearWeights);

% Compute attention coefficients
query = pagemtimes(value, attentionWeights(:, 1, :));
key = pagemtimes(value, attentionWeights(:, 2, :));

attentionCoefficients = query + permute(key,[2, 1, 3]);
attentionCoefficients = leakyrelu(attentionCoefficients,0.2);

% Compute masked attention coefficients
mask = -10e9 * (1 - adjacency);
attentionCoefficients = attentionCoefficients + mask;

% Compute normalized masked attention coefficients
normAttentionCoeff = softmax(attentionCoefficients,DataFormat = "BCU");

% Normalize features using normalized masked attention coefficients
headOutputFeatures = pagemtimes(normAttentionCoeff,value);

% Aggregate features from multiple heads
if strcmp(aggregation, "cat")
    outputFeatures = headOutputFeatures(:,:);
else
    outputFeatures =  mean(headOutputFeatures,3);
end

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

function ANorm = normalizeAdjacency(A)

% Add self connections to adjacency matrix.
A = A + speye(size(A));

% Compute inverse square root of degree.
degree = sum(A, 2);
degreeInvSqrt = sparse(sqrt(1./degree));

% Normalize adjacency matrix.
ANorm = diag(degreeInvSqrt) * A * diag(degreeInvSqrt);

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

function mustSumToOne(v)
% Validate that value sums to one.

if sum(v,"all") ~= 1
    error("Value must sum to one.")
end

end


function [nodeSignals, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsGNN, ...
    muX, sigsqX, modelPath)
    
    %% Features
    numObservations = size(X,1);

    b = X(:,1);
    h = X(:,2);
    fcu1 = X(:,3);
    pu1 = X(:,5);
    ex1 = X(:,6);
    ey1 = X(:,7);
    mux1 = X(:,8);
    muy1 = X(:,9);
    bhratio = b./h;
    b60 = 60./b;
    h60 = 60./h;
    punorm = pu1 ./ (b .* h .* fcu1);
    mux_norm = mux1 ./ (b.* h.^2 .* fcu1) ;
    muy_norm = muy1 ./ (h.* b.^2 .* fcu1) ;
    ex1_h = ex1./h;
    ey1_b = ey1./b;
    As = zeros(numObservations,1);
    for i=1:numObservations
        idx=(i-1)*3+1:i*3;
        As(i,1)=sum(AsGNN(idx,1));
    end
    
    % Note: Adjust based on your actual feature columns
    % Your model expects: b, h, ex1, ey1, As, b_h_ratio, b60_ratio, h60_ratio, 
    % Pu1_normalized, Mux1_normalized, Muy1_normalized, ex1_h_ratio, ey1_b_ratio
    % But you're currently using X(:,4:7) which may not match
    features = [b, h, ex1, ey1, As, bhratio, b60,...
                h60, punorm, mux_norm, muy_norm, ex1_h, ey1_b]; 
    
    % Normalizing data for CA-ML
    features = (features - muX) ./ sqrt(sigsqX);

    %% Load and predict using XGBoost JSON model
    
    % Check if the model file exists
    if ~exist(modelPath, 'file')
        error('Model file %s not found. Please check the path.', modelPath);
    end
    % mdlXGBoostClass = importModelFromXGBoost(modelPath);

    % Make predictions
    classRDP = predict_xgboost_python(modelPath, features)';

    % classRDP = predict(mdlXGBoostClass, features);

    %% Call model for node signals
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
    % Verify XGBoost is available in Python
    try
        py.importlib.import_module('xgboost');
    catch
        error('Python XGBoost package not found. Run: pip install xgboost');
    end

    % Load model and predict
    try
        % Convert MATLAB array to Python numpy array
        pyFeatures = py.numpy.array(features);
        
        % Load the XGBoost model
        xgb_model = py.xgboost.XGBClassifier();
        xgb_model.load_model(modelPath);
        
        % Make predictions
        pyPredictions = xgb_model.predict(pyFeatures);
        
        % Method 1: Convert using numpy tolist() first
        predictions_list = pyPredictions.tolist();
        classRDP = double(predictions_list) + 1;
        
    catch ME
        error('Failed to predict with Python XGBoost: %s', ME.message);
    end
end


function [adjacencyDataTrain,adjacencyDataValidation,adjacencyDataTest,...
    ATrain,AValidation,ATest,labelsTrain,labelsValidation,labelsTest,...
    XTrain,XValidation,XTest,muX,sigsqX]=dataTrainPIGNN(X,idxTrain,...
    idxValidation,idxTest,adjacency,numNodesGNN,nodesAb1to3)

n=length(X(:,1));
numObservations=n;

%% Adjacency
adjacency=repmat(adjacency,[1,1,numObservations]);

%% Features
Cc=50;
b=X(:,1);
h=X(:,2);

ex=X(:,6);
ey=X(:,7);
Mx=X(:,8);
My=X(:,9);
exy = 0.5.*(ex+ey);
Mxy = 0.5.*(Mx+My);
Mxh=Mx./(h-Cc);
Myb=My./(b-Cc);
MxbMyh=0.5.*(Mxh+Myb);

features1 = [MxbMyh, X(:,4:5), exy, Mxy];  % node 1 = corners
features2 = [Mxh,    X(:,4:5), ex,  Mx];  % node 2 - top bottom
features3 = [Myb,    X(:,4:5), ey,  My];  % node 3 - left right

numFeatures = size(features1,2);
DataX=zeros(numNodesGNN,numFeatures,numObservations);
for i=1:numObservations
    features=[features1(i,:);
              features2(i,:);
              features3(i,:)];
    
    DataX(:,:,i)=features;
end

%% Partition of data

% node adjacency data
adjacencyDataTrain = adjacency(:,:,idxTrain);
adjacencyDataValidation = adjacency(:,:,idxValidation);
adjacencyDataTest = adjacency(:,:,idxTest);

% feature data
DataXTrain = DataX(:,:,idxTrain);
DataXValidation = DataX(:,:,idxValidation);
DataXTest = DataX(:,:,idxTest);

% target data
AsDataTrain = nodesAb1to3(idxTrain,:);
AsDataValidation = nodesAb1to3(idxValidation,:);
AsDataTest = nodesAb1to3(idxTest,:);

% Validation partition

% Train partition
[ATrain,XTrain,labelsTrain] = preprocessData(adjacencyDataTrain,DataXTrain,AsDataTrain);

% Validation partition
[AValidation,XValidation,labelsValidation] = preprocessData(adjacencyDataValidation,DataXValidation,AsDataValidation);

% Test partition
[ATest,XTest,labelsTest] = preprocessData(adjacencyDataTest,DataXTest,AsDataTest);

%% Normalizing data based on training data
muX = mean(XTrain);
sigsqX = var(XTrain,1);
XTrain = (XTrain - muX)./sqrt(sigsqX);
XValidation = (XValidation - muX)./sqrt(sigsqX);

XTest = (XTest - muX)./sqrt(sigsqX);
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


function Aso3=predictAso(X,nbatches)
    Ccx=50;
    Ccy=50;
    
    b = X(:,1);
    h = X(:,2);
    fcu=X(:,3);
    poc = X(:,4);
    Pu = X(:,5);
    ex = X(:,6);
    ey = X(:,7);
    Mx = X(:,8);
    My = X(:,9);
    
    exy = 0.5.*(ex+ey);
    Mxy = 0.5.*(Mx+My);
    Mxh=Mx./(h-Ccy);
    
    Myb=My./(b-Ccx);

    MxbMyh=0.5.*(Mxh+Myb);
    
    features1 = [MxbMyh, fcu,poc,Pu, exy, Mxy];  % node 1 = corners
    features2 = [Mxh,    fcu,poc,Pu, ex,  Mx];  % node 2 - top bottom
    features3 = [Myb,    fcu,poc,Pu, ey,  My];  % node 3 - left right
    
    %% Adjacency matrix
    % GNN architecture
    elements=[1 2 3;
              2 3 1];

    numNodesGNN=3;
    % Adjancency matrix
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements,2)
        % The following logic specifies each node in an element is connected to
        % each other node in that element.
        nodesForElement = elements(:,i);
        for node = nodesForElement
            adjacency(nodesForElement,node) = 1;
        end
    end
    paramGAT=load("GAT_As_3DSym_10000.mat");
    numHeadsGAT = load("nHeads_GAT_As_3DSym_10000.mat");
    
    muX=[437637.322195570,34.6088053841840,27.7481772293887,-1047330.24134184,189.972658440830,196004171.603337];
    sigsqX=[140226513699.639,50.1974995824277,156.279546593377,540310095268.559,12715.7603760135,3.78150006874634e+16];

    [ATest,XTest]=dataPlainGNN(features1,features2,features3,adjacency,...
                                numNodesGNN,muX,sigsqX);

    n = size(X,1);
    % Batch partition
    ngraphsBatch=fix(n/nbatches);

    nnodesBatch=ngraphsBatch*3;
    Aso3 = dlarray([]);
    ds=cell(nbatches,1);
    for i=1:nbatches
        i1=(i-1)*nnodesBatch+1;
        i2=(i)*nnodesBatch;
    
        if i==nbatches
            ngraphsBatchFinal=n-(i-1)*ngraphsBatch;
            A = sparse([]);
            for j=1:ngraphsBatchFinal
                A = blkdiag(A,adjacency);
            end
            ds{i,1}=XTest(i1:end,:);
        else
            A = sparse([]);
            for j=1:ngraphsBatch
                A = blkdiag(A,adjacency);
            end
            ds{i,1}=XTest(i1:i2,:);
        end
        
        % Now call predict on the model object on each batch
        Aso3Batch = GNNAsModel2FC1GAT2FC(paramGAT.parameters,ds{i,1},A,numHeadsGAT.numHeads);
    
        Aso3 = cat(1, Aso3, Aso3Batch); 
    end

    muY1 = 1.369665022311432e+03;
    muY2 = 9.576756243909874e+02;
    muY3 = 6.411733457260251e+02;

    sigsqY1 = 2.338328242761995e+06;
    sigsqY2 = 1.600127098767903e+06;
    sigsqY3 = 4.508495510186610e+05;
    for i=1:n
        i1=(i-1)*3+1;
        i2=(i)*3;

        Aso3(i1,1) = Aso3(i1,1) * sqrt(sigsqY1) + muY1;
        Aso3(i1+1,1) = Aso3(i1+1,1) * sqrt(sigsqY2) + muY2;
        Aso3(i2,1) = Aso3(i2,1) * sqrt(sigsqY3) + muY3;
    end

end

function [ATest,XTest]=dataPlainGNN(features1,...
    features2,features3,adjacency,numNodesGNN,muX,sigsqX)

[numObservations,numFeatures]=size(features1);

%% Adjacency
adjacency=repmat(adjacency,[1,1,numObservations]);

DataX=zeros(numNodesGNN,numFeatures,numObservations);
for i=1:numObservations
    features=[features1(i,:);
              features2(i,:);
              features3(i,:)];

    DataX(:,:,i)=features;
end

%% Partition of data
idxTest=1:1:numObservations;
% node adjacency data
adjacencyDataTest = adjacency(:,:,idxTest);

% feature data
DataXTest = DataX(:,:,idxTest);

% Test partition
[ATest,XTest] = preprocessDataAsPlainGNN(adjacencyDataTest,DataXTest);

%% Normalizing on training data

XTest = (XTest - muX)./sqrt(sigsqX);
XTest = dlarray(XTest);
end

%% Function appendix
function [dsTrain,muY,sigsqY,XTestPIGNN,TValidation,XValidationPIGNN,...
    labelsTest,AValidation,ATest,dataAsTest,AsLabelTest,adjacencyDataTrain,...
    meanXNL,sigsqXNL]=preprocessClassData(DR,AsoPlainGNN,realCaseRDP,classRDP,...
    nbatches,classRebarTrain)
    
    %% Preprocess data 
    
    X = DR(:,1:9);
    n=length(DR(:,1));
    
    Y1 = [];
    i = 0;
    AsGNN = [];
    AsData = [];
    Xe = [];
    fcu = [];
    b = [];
    h = [];
    Pu1 = [];
    L = [];
    Mxy = [];
    EI = [];
    EstimatedclassRebar = [];
    u1L = [];
    x0L = [];

    for j=1:n
        YAs3(j,:) = [DR(j,10).*DR(j,13).^2*pi/4,...
                  2*DR(j,11).*DR(j,14).^2*pi/4,...
                  2*DR(j,12).*DR(j,15).^2*pi/4];
    
        As3(j,:)=[YAs3(j,:)]./sum(YAs3(j,:));
        j1 = (j-1)*3+1;
        j2 = j*3;
        if all([sum(As3(j,:))>0,realCaseRDP(j)==classRebarTrain]) 
            i = i + 1 ;
            AsGNN(1,i)=([sum(AsoPlainGNN(j1:j2,1))]);
            AsData(i,1)=([sum(YAs3(j,:))]);
    
            Xe(i,:) = X(j,:);
            fcu(1,i) = DR(j,3);
            b(1,i)=DR(j,1);
            h(1,i)=DR(j,2);
            Pu1(1,i)=DR(j,5);
            Mux1=DR(j,8);
            Mux2=DR(j,9);
            L(1,i)=3000;
            Mxy(:,i) = [Mux1 ; Mux2];
            Ic=b(1,i)*h(1,i)^3/12;
            Ec=(3.46*sqrt(fcu(1,i))+3.21)*1e3;
            
            EI(1,i)=Ec*Ic;
    
            EstimatedclassRebar(:,i) = classRDP(j,:)';
    
            %% Data points to enforce BC (rebar cross-section area quantities)
            u1L(:,i)=As3(j,:);
            x0L(:,i)=[10,L(1,i)-10]';
            
            Y1=[Y1;
                As3(j,:)];
        end
    end
    % If no samples for this class, return empty
    if i == 0
        dsTrain = {};
        muY = [0,0,0];
        sigsqY = [1,1,1];
        XTestPIGNN = [];
        TValidation = [];
        XValidationPIGNN = [];
        labelsTest = [];
        AValidation = [];
        ATest = [];
        dataAsTest = [];
        AsLabelTest = [];
        return;
    end
    
    % Update n total samples, in case only a portion of the original size
    % is required
    
    n = size(EI,2);
    
    %% Normalize targets (Optional)
    Y1_norm=Y1(:,1); % rebar group 1: corners
    Y2_norm=Y1(:,2); % rebar group 2: top-bottom
    Y3_norm=Y1(:,3); % rebar group 3: left-right
    
    %  Change variable "targetNorm" to true if normalization of targets is 
    % required. Recommended only for Bayesian Optimization of hyperparameters
    targetNorm=false
    
    if targetNorm
        muY1 = mean(Y1_norm);
        sigsqY1 = var(Y1_norm,1);
    
        muY2 = mean(Y2_norm);
        sigsqY2 = var(Y2_norm,1);
    
        muY3 = mean(Y3_norm);
        sigsqY3 = var(Y3_norm,1);
    else
        muY1=0;
        muY2=0;
        muY3=0;
        
        sigsqY1=1;
        sigsqY2=1;
        sigsqY3=1;
    end
    muY=[muY1,muY2,muY3];
    sigsqY=[sigsqY1,sigsqY2,sigsqY3];
    
    Y1(:,1) = (Y1_norm - muY1)./sqrt(sigsqY1);
    Y1(:,2) = (Y2_norm - muY2)./sqrt(sigsqY2);
    Y1(:,3) = (Y3_norm - muY3)./sqrt(sigsqY3);
    
    u1L(1,:) = (u1L(1,:) - muY1)./sqrt(sigsqY1);
    u1L(2,:) = (u1L(2,:) - muY2)./sqrt(sigsqY2);
    u1L(3,:) = (u1L(3,:) - muY3)./sqrt(sigsqY3);
    
    % Get the indeces of training, validation and testing data with function 
    % trainingPartitions attahced in the Function appendix.
    [idxTrain,idxValidation,idxTest] = trainingPartitions(n,[0.7 0.15 0.15]);
    nTrain=length(idxTrain);
    nValidation=length(idxValidation);
    nTest=length(idxTest);
    
    % Prepare spatial data for training PINN
    
    X = x0L;
    
    dataMTrain = Mxy(:,idxTrain);
    
    dataLTrain = L(1,idxTrain);
    
    dataPuTrain = Pu1(1,idxTrain);
    
    dataEITrain = EI(1,idxTrain);
    
    databTrain = b(1,idxTrain);
    
    datahTrain = h(1,idxTrain);
    
    datafcuTrain = fcu(1,idxTrain);
    
    dataAsTrain = AsGNN(1,idxTrain);
    dataAsTest = AsGNN(1,idxTest);
    
    dataClassRebarTrain = EstimatedclassRebar(1,idxTrain);
    
    % BCs
    nodesAb1to3 = u1L';
    
    % Real optimum amount of rebar
    AsLabelTest=AsData(idxTest,1);
    
    %% Prepare Training/Validation/Test data - Convertion to DL arrays
    % Training data
    dataMTrain = dlarray(dataMTrain , "BC");
    dataLTrain = dlarray(dataLTrain , "BC");
    dataPuTrain = dlarray(dataPuTrain , "BC");
    dataEITrain = dlarray(dataEITrain , "BC");
    databTrain = dlarray(databTrain , "BC");
    datahTrain = dlarray(datahTrain , "BC");
    datafcuTrain = dlarray(datafcuTrain , "BC");
    dataAsTrain = dlarray(dataAsTrain , "BC");
    
    pdeCoeffsTrain=dlarray([dataMTrain,dataLTrain,dataEITrain,databTrain,...
                            datahTrain,datafcuTrain,dataPuTrain,dataAsTrain],"BC");
    
    %% GNN architecture
    elements=[1 2 3;
              2 3 1];
    
    %% Adjacency matrix
    numNodesGNN=3;
    % Adjancency matrix
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements,2)
        % The following logic specifies each node in an element is connected to
        % each other node in that element.
        nodesForElement = elements(:,i);
        for node = nodesForElement
            adjacency(nodesForElement,node) = 1;
        end
    end
    
    %% Prepare the data related to the coordinates of the BC points
    % X coordinates of BC points
    XBC=zeros(n,2,2);
    for i=1:n
        for j=1:2
            XBC(i,j,j)=X(j,i);
        end
    end
    XBC = double(permute(XBC, [2 3 1]));
    
    %% Partition of data
    % Further proceed to partition the data with the random indeces previously 
    % generated.
    
    % feature data - BCs locations
    XBCTrain = XBC(:,:,idxTrain);
    
    % Train partition - X cooordinates of BC points
    [XBCTrain] = preprocessDataXBC(XBCTrain,2);

    %% Gather data
    [adjacencyDataTrain,adjacencyDataValidation,adjacencyDataTest,ATrain,...
      AValidation,ATest,labelsTrain,labelsValidation,labelsTest,...
      XTrainPIGNN,XValidationPIGNN,XTestPIGNN,meanXNL,sigsqXNL]=dataTrainPIGNN...
      (Xe,idxTrain,idxValidation,idxTest,adjacency,numNodesGNN,nodesAb1to3);
    
    %% Specify Training Options
    
    TTrain = labelsTrain;
    TValidation = labelsValidation;
    
    XBCTrain = dlarray(XBCTrain);
    XTrainPIGNN= dlarray(XTrainPIGNN);
    XValidationPIGNN = dlarray(XValidationPIGNN);
    
    ngraphsTrain=size(XTrainPIGNN,1)/3;
    ngraphsBatchTrain=fix(ngraphsTrain/nbatches);
    nnodesBatchTrain=ngraphsBatchTrain*3; % 3 nodes per graph
    nBCBatchTrain=ngraphsBatchTrain*2; % 2 BC per graph
    dsTrain=cell(nbatches,4);
    for i=1:nbatches
        i1=(i-1)*nnodesBatchTrain+1;
        i2=(i)*nnodesBatchTrain;
    
        i11=(i-1)*nBCBatchTrain+1;
        i21=i*nBCBatchTrain;
    
        i12=(i-1)*ngraphsBatchTrain+1;
        i22=i*ngraphsBatchTrain;
    
        dsTrain{i,1}=XBCTrain(i11:i21,:);
        dsTrain{i,2}=TTrain(i1:i2,:);
        dsTrain{i,3}=XTrainPIGNN(i1:i2,:);
        dsTrain{i,4}=pdeCoeffsTrain(:,i12:i22);
    end
end
