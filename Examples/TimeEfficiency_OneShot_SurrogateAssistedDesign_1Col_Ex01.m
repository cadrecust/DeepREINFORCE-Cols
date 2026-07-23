
clear all
clc
%% PIGNN for optimization design of rebar in Rectangular Concrete columns

% Top-Bottom rebar 
% Note: Training this network is a computationally intensive task. To make 
% the example run quicker, this example skips the training step and loads 
% a pretrained network. To instead train the network, set the doTraining variable to true.

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_20000.xlsx');

DR1=A.data;

n=length(DR1(:,1));
subsize=100;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

n=length(DR(:,1));

% Input features

X = DR(:,1:9);

%% Node signals from Constructability-awareness
muX_CAGNN=[504.843089921545,...
           505.846409173205,...
           21.8255884127942,...
       	   -944403.468240797,...
           196.493663246832,...
           196.661134580567];

sigqX_CAGNN=[16420.4189519491,...
             16307.4761081081,...
             128.856424291668,...
             419737593429.017,...
             15474.1570207991,...
             15564.4253029977];

[nodesValuesGraphX,classRDP]=NodeSignals_CA_ML_ColsRec3DSym(X,muX_CAGNN,...
                                                            sigqX_CAGNN);

%% Optimum total rebar area
AsoPlainGNN = extractdata(predictAso(X,10));

%% Process data for training, validation and testing

nSubBatches=4;

[muYClasses,sigsqYClasses,XTestPIGNN,labelsTest0,ATest,dataAsTest,AsLabelTest,...
YAs3]=preprocessClassData(DR,AsoPlainGNN,classRDP,nSubBatches);

%% Testing

nHeadsParamHANCols=load(strcat("nHeads_CPyRO_HANet_Cols_Kxy_10000",".mat"));
paramHANCols=load(strcat("CPyRO_HANet_Cols_Kxy_10000",".mat"));

nGraphsTest=size(labelsTest0,1)/3;

% Denormalize targets and outputs
for i=1:nGraphsTest
    i1=(i-1)*3+1;
    i2=(i)*3;
    
    YTestHAN(i1:i2,1) = model1FC1GAT1FC(paramHANCols.pignn,XTestPIGNN(i1:i2,:),...
        ATest(i1:i2,i1:i2),nHeadsParamHANCols.numHeads,false,classRDP(i,1));

    YTestHAN(i1:i2,1) = YTestHAN(i1:i2,1).*dataAsTest(1,i);
    
    labelsTest0(i1:i2,1) = YAs3(i,:)';
end
%% One-shot surrogate-assisted optimization design

fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
HCols=4000;

Ccx=50;
Ccy=50;

%% Rebar data
% Available commercial rebar diameters (in eight-of-an-inch)
                %type diam
rebarAvailable=[1 6;
                2 8;
                3 10;
                4 12;
                5 16;
                6 20;
                7 25;
                8 32;
                9 40
                10 50]; % mm^2

%% Construction performance
ucfactors=zeros(1,11);
ucwire=4.5;
uclinks=5;
ucrebar=6;
quantwire=0.05;
quantlinks=0.105;

ucLorry=880;
quantLorry=1/1000;

perfManCutBend=1/600;
ucManCutBend=1945;
ucManTyeAssem=2091;
perfManTyeAssem=1/200;

ucfactors(1)=ucwire;
ucfactors(2)=uclinks;
ucfactors(3)=ucrebar;
ucfactors(7)=quantwire;
ucfactors(8)=quantlinks;
ucfactors(4)=ucManCutBend;
ucfactors(6)=ucLorry;
ucfactors(9)=quantLorry;
ucfactors(10)=perfManCutBend;
ucfactors(5)=ucManTyeAssem;
ucfactors(11)=perfManTyeAssem;

%% Optimization design function
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

j=0;
n1=1;
n2=nGraphsTest;
for i=n1:n2
    i1=(i-1)*3+1;
    i2=i*3;

    b=DR(i,1);
    h=DR(i,2);
    fcu=DR(i,3);
    poc100=DR(i,4);
    Pu=-poc100/100*0.45*b*h*fcu;
    ex=DR(i,6);
    ey=DR(i,7);
    Mux=abs(Pu*ex);
    Muy=abs(Pu*ey);

    loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)
    
    %% Optimization design
    Ao3Cols=extractdata(YTestHAN([i1:i2],1)');

    t11=datetime;
    [bestAs1,WeightCol1,Diam31,Nb3Cols1,bestCS1,bestCostRebar1,sepRebarXY1,bestcxy1,...
    bestMr1,bestEff1,bestDiagram1,bestDistrRebar1,bestlistDiamRebar1,isfeasible1]=...
    SAOptColRCSym3DiamElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([4:10]',:),...
    loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao3Cols,0,1);
    
    t12=datetime;

    tv1(i)=seconds(t12-t11);
    
    t21=datetime;

    [bestAs2,WeightCol2,Diam32,Nb3Cols2,bestCS2,bestCostRebar2,...
    sepRebarXY2,bestcxy2,bestMr2,bestEff2,bestDiagram2,bestDistrRebar2,bestlistDiamRebar2,...
    isfeasible2]=OptimDesignRCColSym3DiamPSO(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([4:10]',:),...
    loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao3Cols,1);

    t22=datetime;
    
    tv2(i)=seconds(t22-t21);
    
    t31=datetime;
    [bestAs3,WeightCol3,Diam33,Nb3Cols3,bestCS3,bestCostRebar3,...
    sepRebarXY3,bestcxy3,bestMr3,bestEff3,bestDiagram3,bestDistrRebar3,bestlistDiamRebar3,...
    isfeasible3]=SAOptColRCSym3DiamPSOElm(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([4:10]',:),...
    loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,sum(Ao3Cols),0,1);
    
    t32=datetime;
    
    tv3(i)=seconds(t32-t31);
end
meanTime1=mean(tv1)
meanTime2=mean(tv2)
meanTime3=mean(tv3)


%% Function appendix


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
        Z1 = dropout(Z1,0.1,training);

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
        Z1 = dropout(Z1,0.1,training);
        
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
        Z1 = dropout(Z1,0.1,training);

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
    
    % Decoder layer 1
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = elu(Z3);
    Z4 = dropout(Z4,0.1,training);

    % Decoder layer 2
    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Z5 = SelectiveDropout(Z5, 0.4, true, nodesignal);
    Z5 = elu(Z5);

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


function [nodeSignals,classRDP]=NodeSignals_CA_ML_ColsRec3DSym(X,muX,sigsqX)
    
    %% Features
    b=X(:,1);
    h=X(:,2);
    
    features = [b,h, X(:,4:7)]; 
    
    numObservations=size(features,1);

    % Normalizing data for CA-ML
    %muX = mean(features);
    %sigsqX = var(features,1);

    features = (features - muX)./sqrt(sigsqX);

    %% Load and predict
    
    loadedData = load('AdaBoost_ClassRebar_ColsRec3DSym_3Class_20000.mat');
    % Inspect what variables are inside the .mat file (run once)
    disp(fieldnames(loadedData));
    
    modelName = 'AdaBoost_ClassRebar_ColsRec3DSym_3Class';   
    if isfield(loadedData, modelName)
        AdaBoostModel = loadedData.(modelName);
    else
        % Fallback: take the first (and usually only) variable
        fn = fieldnames(loadedData);
        AdaBoostModel = loadedData.(fn{1});
        warning('Using variable "%s" from the .mat file', fn{1});
    end
    
    % Call model
    [classRDP, ~] = predict(AdaBoostModel, features);
    classRDP = str2double(string(classRDP));

    %% Call model
    
    nodeSignals = zeros(numObservations,3);
    for i=1:numObservations
        if classRDP(i,1) ==1
            nodeSignals(i,:)=[1,1,0];
        elseif classRDP(i,1) ==2
            nodeSignals(i,:)=[1,0,1];
        elseif classRDP(i,1) ==3
            nodeSignals(i,:)=[1,1,1];
        end
    end
    nodeSignals = dlarray(nodeSignals);
end

function [adjacencyDataTest,ATest,labelsTest,XTest]=dataTrainPIGNN(X,idxTest,...
    adjacency,numNodesGNN,nodesAb1to3,classRDPX)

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
adjacencyDataTest = adjacency(:,:,idxTest);

DataXTest = DataX(:,:,idxTest);

AsDataTest = nodesAb1to3(idxTest,:);

% Test partition
[ATest,XTest,labelsTest] = preprocessData(adjacencyDataTest,DataXTest,AsDataTest);

%% Normalizing data based on training data
muXClass1=[4.1194e5,22.0752,-9.2748e5,200.3617,1.8694e8];
sigsqXClass1=[1.3186e11,124.4036,4.1714e11,1.2905e4,3.5346e16];

muXClass2=[4.3928e5,22.8225,-9.5841e5,200.6485,1.98e8];
sigsqXClass2=[1.3977e11,129.3883,4.2881e11,1.275e4,3.5971e16];

muXClass3=[3.5471e5,20.5688,-9.2386e5,187.7978,1.6596e8];
sigsqXClass3=[1.0279e11,124.0231,4.0693e11,1.2949e4,2.5969e16];
for i=1:numObservations
    i1=(i-1)*3+1;
    i2=i*3;
    if classRDPX(i,1)==1
        muX=muXClass1;
        sigsqX=sigsqXClass1;
    elseif classRDPX(i,1)==2
        muX=muXClass2;
        sigsqX=sigsqXClass2;
    elseif classRDPX(i,1)==3
        muX=muXClass3;
        sigsqX=sigsqXClass3;
    end

    XTest(i1:i2,:) = (XTest(i1:i2,:) - muX)./sqrt(sigsqX);
end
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
    paramGAT=load("GAT_As_Section_ColsRec3DSym_10000.mat");
    numHeadsGAT = load("nHeads_GAT_As_ColsRec3DSym_10000.mat");
    
    muX=[398174.858344065,...
         37.3404979943995,...
         21.7634148187391,...
         -939316.655471884,...
         195.558162415803,...
         183194887.291399];

    sigsqX=[124419852783.543,...
            31.1810413625376,...
            126.217545956510,...
            422580168039.955,...
            12745.5277796246,...
            3.25975037480910e+16];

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

    muY1 = 1.438537056819454e+03;
    muY2 = 8.187367905704685e+02;
    muY3 = 5.279725464798103e+02;

    sigsqY1 = 2.250977331459643e+06;
    sigsqY2 = 1.307924239440582e+06;
    sigsqY3 = 4.835878972135258e+05;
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
function [muY,sigsqY,XTestPIGNN,labelsTest,ATest,dataAsTest,AsLabelTest,YAs3]=...
    preprocessClassData(DR,AsoPlainGNN,classRDP,nbatches)
    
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
    
    u1L = [];
    x0L = [];

    for j=1:n
        YAs3(j,:) = [DR(j,10).*DR(j,13).^2*pi/4,...
                  2*DR(j,11).*DR(j,14).^2*pi/4,...
                  2*DR(j,12).*DR(j,15).^2*pi/4];
    
        As3(j,:)=[YAs3(j,:)]./sum(YAs3(j,:));
        j1 = (j-1)*3+1;
        j2 = j*3;
        if all([sum(As3(j,:))>0]) 
            i = i + 1 ;
            AsGNN(1,i)=sum(AsoPlainGNN(j1:j2,1));
            AsData(i,1)=sum(YAs3(j,:));
    
            Xe(i,:) = X(j,:);
            classRDPX(i,1)=classRDP(i,1);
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
    
            %% Data points to enforce BC (rebar cross-section area quantities)
            u1L(:,i)=As3(j,:);
            x0L(:,i)=[10,L(1,i)-10]';
            
            Y1=[Y1;
                As3(j,:)];
        end
    end
    % If no samples for this class, return empty
    if i == 0
        muY = [0,0,0];
        sigsqY = [1,1,1];
        XTestPIGNN = [];
        labelsTest = [];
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
    
    idxTest=[1:1:n];

    % Prepare spatial data for training PINN
    
    dataAsTest = AsGNN(1,idxTest);

    % BCs
    nodesAb1to3 = u1L';
    
    % Real optimum amount of rebar
    AsLabelTest=AsData(idxTest,1);
    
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
    
    %% Gather data
    [adjacencyDataTest,ATest,labelsTest,XTestPIGNN]=dataTrainPIGNN...
      (Xe,idxTest,adjacency,numNodesGNN,nodesAb1to3,...
      classRDPX);
    
end
