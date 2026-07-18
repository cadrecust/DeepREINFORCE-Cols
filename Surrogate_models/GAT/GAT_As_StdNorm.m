
clc
clear all
%rng(42);
%% Plain GNN - Node regression
%% For optimization design of rebar in Rectangular Concrete columns

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_20000.xlsx');

DR1=A.data;

n=length(DR1(:,1));
subsize=10000;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

n=length(DR(:,1));

%% Training 

doTraining = true;

numObservations=n;
j=0;
Y1 = [];
for i=1:numObservations
    if sum(DR(i,10:12))>0
        j=j+1;
        As3(j,:)=[DR(i,10).*DR(i,13).^2*pi/4,...
                  2*DR(i,11).*DR(i,14).^2*pi/4,...
                  2*DR(i,12).*DR(i,15).^2*pi/4];
        Y1=[Y1;
            As3(j,:)];

        % Input features
        X(j,:) = DR(i,1:9);
    end

end

% normalize targets
Y1_norm=Y1(:,1); % rebar group 1: corners
Y2_norm=Y1(:,2); % rebar group 2: top-bottom
Y3_norm=Y1(:,3); % rebar group 3: left-right

%  Change variable "targetNorm" to true if normalization of targets is 
% required. Recommended only for Bayesian Optimization of hyperparameters
targetNorm=true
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
Y1(:,1) = (Y1_norm - muY1)./sqrt(sigsqY1);
Y1(:,2) = (Y2_norm - muY2)./sqrt(sigsqY2);
Y1(:,3) = (Y3_norm - muY3)./sqrt(sigsqY3);

n=length(Y1(:,1));
numObservations=ceil(n);

YN1=Y1(:,1); % Node 1: CORNERS
YN2=Y1(:,2); % Node 2: TOP/BOTTOM
YN3=Y1(:,3); % Node 3: LEFT/RIGHT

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

features1 = [MxbMyh, X(:,3:5), exy, Mxy];  % node 1 = corners
features2 = [Mxh,    X(:,3:5), ex,  Mx];  % node 2 - top bottom
features3 = [Myb,    X(:,3:5), ey,  My];  % node 3 - left right

[ATrain,AValidation,ATest,adjacencyDataTrain,adjacencyDataValidation,...
adjacencyDataTest,XTrain,XValidation,XTest,labelsTrain,labelsValidation,...
labelsTest,muX,sigsqX]=dataPlainGNN(features1,features2,features3,YN1,...
YN2,YN3,adjacency,numNodesGNN);

if doTraining
    
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    
    numInputFeatures = size(XTrain,2);
    
    sz = [numInputFeatures numHiddenFeatureMaps1];
    numOut = numHiddenFeatureMaps1;
    numIn = numInputFeatures;
    
    parameters.Embedding1.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Embedding1.b = initializeZeros([1,numOut]);

    % Embedding Connected Layer 2
    numHiddenFeatureMaps2 = 64;
    sz = [numHiddenFeatureMaps1 numHiddenFeatureMaps2];
    numOut = numHiddenFeatureMaps2;
    numIn = numHiddenFeatureMaps1;
    
    parameters.Embedding2.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Embedding2.b = initializeZeros([1,numOut]);
    
    % Graph attention operation
    numHeads=struct;
    numHeads.attn1=4;
    
    % First attention layer
    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps2];
    numOut = numHiddenFeatureMaps2;
    numIn = numHiddenFeatureMaps2;
    
    parameters.attn1.Weights.linearWeights = initializeGlorot(sz,numOut,numIn,'double');
    parameters.attn1.Weights.attentionWeights = initializeGlorot([numOut 2],1,2*numOut,'double');

    % Decoder Connected Layer 1
    sz = [numHiddenFeatureMaps2 numHiddenFeatureMaps1];
    numOut = numHiddenFeatureMaps1;
    numIn = numHiddenFeatureMaps2;
    
    parameters.Decoder1.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Decoder1.b = initializeZeros([1,numOut]);

    % Decoder Connected Layer 2
    numClasses = 1;
    sz = [numHiddenFeatureMaps1, numClasses];
    numOut = numClasses;
    numIn = numHiddenFeatureMaps1;
    
    parameters.Decoder2.Weights = initializeGlorot(sz,numOut,numIn,"double");
    parameters.Decoder2.b = initializeZeros([1,numOut]);

    %% Training
    
    XTrain = dlarray(XTrain);
    XValidation = dlarray(XValidation);
    TTrain = labelsTrain;
    TValidation = labelsValidation;

    initialLearnRate = 0.02;
    learnRateDecay = 0.001;
    
    nbatches=4;
    
    numEpochs = 600/nbatches;
    ngraphsTrain=size(XTrain,1)/3;
    ngraphsBatchTrain=fix(ngraphsTrain/nbatches);
    nnodesBatchTrain=ngraphsBatchTrain*3;
    
    dsTrain=cell(nbatches,2);
    for i=1:nbatches
        i1=(i-1)*nnodesBatchTrain+1;
        i2=(i)*nnodesBatchTrain;
    
        dsTrain{i,1}=XTrain(i1:i2,:);
        dsTrain{i,2}=TTrain(i1:i2,:);
    end

    validationFrequency = 10;
    
    trailingAvg = [];
    trailingAvgSq = [];
    
    monitor = trainingProgressMonitor( ...
        Metrics=["TrainingLoss","ValidationLoss"], ...
        Info="Epoch", ...
        XLabel="Epoch");
    
    groupSubPlot(monitor,"Loss",["TrainingLoss","ValidationLoss"])
    epoch = 0;
    iteration = 0;
    learningRate = initialLearnRate / sqrt(nbatches);
    while epoch < numEpochs && ~monitor.Stop
        epoch = epoch + 1;
        for j = 1:  nbatches
            iteration = iteration + 1;
            
            XTrain=dsTrain{j,1};
            TTrain=dsTrain{j,2};
             
            ATrain = sparse([]);
            
            ngraphsBatchTrain = nnodesBatchTrain/3;
            for i=1:ngraphsBatchTrain
                A=adjacencyDataTrain(:,:,i);
                ATrain = blkdiag(ATrain,A);
            end
            % Evaluate the model loss and gradients.
            [loss(epoch),gradients] = dlfeval(@modelLoss1Fc1Conv1Fc,...
                parameters,XTrain,ATrain,TTrain,numHeads);
        
            % Update the network parameters using the Adam optimizer.
            [parameters,trailingAvg,trailingAvgSq] = adamupdate(parameters,gradients, ...
                trailingAvg,trailingAvgSq,iteration,learningRate);
        
            % Record the training loss and epoch.
            recordMetrics(monitor,iteration,TrainingLoss=loss(epoch));
        
            % Display the validation metrics.
            if iteration == 1 || mod(iteration,validationFrequency) == 0

                YValidation = model1GAT1FC(parameters,XValidation,...
                    AValidation,numHeads);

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
    
    save('GAT_As_Section_ColsRec3DSym_10000','parameters')
    save('nHeads_GAT_As_ColsRec3DSym_10000','numHeads')

else
    nHeadsParamnGATGNNCols = load("nHeads_GAT_As_ColsRec3DSym_10000.mat");
    paramGCNNCols=load("GAT_As_Section_ColsRec3DSym_10000.mat");
end

%% Test model

nGraphsTest=size(XTest,1)/3;
ntest=nGraphsTest;
if doTraining
    YTest = model1GAT1FC(parameters,XTest,ATest,numHeads);
else
    YTest = model1GAT1FC(paramGCNNCols.parameters,XTest,ATest,nHeadsParamnGATGNNCols.numHeads);
end

lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE')
disp(lossTest)

% denormalizing targets and outputs
for i=1:ntest
    i1=(i-1)*3+1;
    i2=(i)*3;
    
    YTest(i1,1) = (YTest(i1,1) * sqrt(sigsqY1) + muY1);
    YTest(i1+1,1) = (YTest(i1+1,1) * sqrt(sigsqY2) + muY2);
    YTest(i2,1) = (YTest(i2,1) * sqrt(sigsqY3) + muY3);

    labelsTest(i1,1) = labelsTest(i1,1) * sqrt(sigsqY1) + muY1;
    labelsTest(i1+1,1) = labelsTest(i1+1,1) * sqrt(sigsqY2) + muY2;
    labelsTest(i2,1) = labelsTest(i2,1) * sqrt(sigsqY3) + muY3;
end

%% Performance assessment - Per rebar group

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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])
Accuracy = wc / (3*ntest);
disp('Accuracy')
disp(Accuracy)


%% Performance assessment - Per rebar boundary (top/bottom - left/right)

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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True vs Plain PIHAN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True vs PIHAN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

Accuracy = wc / (2*ntest);
disp('Accuracy')
disp(Accuracy)


%% Performance assessment - Per rebar boundary (top/bottom - left/right)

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
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Whole section'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

Accuracy = wc / (ntest);
disp('Accuracy')
disp(Accuracy)

%% Function appendix

function Y = model1GAT1FC(parameters,X,A,numHeads)

    Z1= X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = relu(Z1) ;
    
    Z2= Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = relu(Z2) ;

    weights1 = parameters.attn1.Weights;
    numHeadsAttention1 = numHeads.attn1;
    
    [Z3,~] = graphAttention(Z2,A,weights1,numHeadsAttention1,"cat");
    Z3  = elu(Z3) ;
    
    Z4= Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = relu(Z4) ;

    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = Z5 ;
end

function [loss,gradients] = modelLoss1Fc1Conv1Fc(parameters,X,A,T,numHeads)

    Y = model1GAT1FC(parameters,X,A,numHeads);

    mseLoss = mse(Y,T,DataFormat="BC");
    
    loss = mseLoss;
       
    gradients = dlgradient(loss, parameters);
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


function ANorm = normalizeAdjacency(A)

% Add self connections to adjacency matrix.
A = A + speye(size(A));

% Compute inverse square root of degree.
degree = sum(A, 2);
degreeInvSqrt = sparse(sqrt(1./degree));

% Normalize adjacency matrix.
ANorm = diag(degreeInvSqrt) * A * diag(degreeInvSqrt);

end

function mustSumToOne(v)
% Validate that value sums to one.

if sum(v,"all") ~= 1
    error("Value must sum to one.")
end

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

function [ATrain,AValidation,ATest,adjacencyDataTrain,adjacencyDataValidation,...
    adjacencyDataTest,XTrain,XValidation,XTest,labelsTrain,labelsValidation,...
    labelsTest,muX,sigsqX]=dataPlainGNN(features1,features2,features3,YN1,...
    YN2,YN3,adjacency,numNodesGNN)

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
nodesAb1to3 = [YN1(:,1),YN2(:,1),YN3(:,1)];

%% Partition of data
[idxTrain,idxValidation,idxTest] = trainingPartitions(numObservations,[0.7 0.15 0.15]);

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

% Train partition
[ATrain,XTrain,labelsTrain] = preprocessData(adjacencyDataTrain,DataXTrain,AsDataTrain);

% Validation partition
[AValidation,XValidation,labelsValidation] = preprocessData(adjacencyDataValidation,DataXValidation,AsDataValidation);

% Test partition
[ATest,XTest,labelsTest] = preprocessData(adjacencyDataTest,DataXTest,AsDataTest);

%% Normalizing training data
muX = mean(XTrain);
sigsqX = var(XTrain,1);
XTrain = (XTrain - muX)./sqrt(sigsqX);
XValidation = (XValidation - muX)./sqrt(sigsqX);

XTest = (XTest - muX)./sqrt(sigsqX);
XTest = dlarray(XTest);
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


function [features] = preprocessDataCAGNN(XData)

    features = [];
    numNodes=size(XData,1);
    numFeatures=size(XData,2);
    for i = 1:size(XData, 3)
        X = XData(1:numNodes,1:numFeatures,i);
        features = [features; X];
    end

end


function y = elu(x)

    y = max(0, x) + (exp(min(0, x)) -1);

end
function Y=decompSoftmax(x)

    % 1. Reshape to 3 x (N/3)   →  each column becomes one group of 3 elements
    X = reshape(x, 3, []);        
    
    % 3. Apply softmax → it will be applied independently to each column
    Y = softmax(X,DataFormat="CB"); % softmax works along the 'C' dimension
    
    % 4. Reshape back to original column vector shape
    Y = reshape(Y, [], 1);           
end