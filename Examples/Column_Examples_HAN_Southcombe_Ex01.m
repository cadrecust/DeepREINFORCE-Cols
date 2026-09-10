
clc
clear all

bv=[300;250;350];
hv=[400;400;400];
Puv=-[950e3;1250e3;184e3];
Muxv=[95e6;104e6;83.93e6];
Muyv=[65e6;40e6;66.283e6];
fcuv=[30;30;30];
exv=abs(Muxv./Puv);
eyv=abs(Muyv./Puv);
pocv=0.45*fcuv.*bv.*hv;
ppocv=abs(Puv./pocv).*100;
DR = [bv,hv,fcuv,ppocv,Puv,exv,eyv,Muxv,Muyv];


nameClassMdl = 'XGBoost_ClassRebar_ColsRec3DSym_3Class_10000.json';

paramPIHANCols=load("CPyRO_HANet_Cols_5000.mat");
nHeadsParamPIHANCols = load("nHeads_CPyRO_HANet_Cols_5000.mat");

% Input features

X = DR(:,1:9);

% Rebar data

fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
HCols=4000;

Ccx=50;
Ccy=50;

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

% Constructability factors
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

%% Optimum total rebar area
AsoPlainGNN = extractdata(predictAso(X,10));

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
%% Process data for testing

[XTestPIGNN,ATest,dataAsTest]=...
preprocessClassData(DR,extractdata(dlarray(AsoPlainGNN)),classRDP);

%% Testing
nGraphsTest=size(XTestPIGNN,1)/3;
model2use='PIHAN';
if strcmp(model2use,'PIHAN')
    for i=1:nGraphsTest
        i1=(i-1)*3+1;
        i2=(i)*3;
        
        YTestHAN(i1:i2,1) = modelHAN(paramPIHANCols.pignn,XTestPIGNN(i1:i2,:),...
            ATest(i1:i2,i1:i2),nHeadsParamPIHANCols.numHeads,false,classRDP(i,1));
    
        YTestHANAs(i1:i2,1) = YTestHAN(i1:i2,1).*dataAsTest(1,i);
    end

elseif strcmp(model2use,'GAT')
    for i=1:nGraphsTest
        i1=(i-1)*3+1;
        i2=(i)*3;
        
        YTestHANAs(i1:i2,1) = AsoPlainGNN(i1:i2,1);
    end
end
% YTestHANAs = dlarray(AsoPlainGNN);

nColumn=3;
b=DR(nColumn,1);
h=DR(nColumn,2);
fcu=DR(nColumn,3);
poc100=DR(nColumn,4);
Pu=-poc100/100*0.45*b*h*fcu;
ex=DR(nColumn,6);
ey=DR(nColumn,7);
Mux=abs(Pu*ex);
Muy=abs(Pu*ey);

loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)

Ao3Cols=extractdata(YTestHANAs');

nfigs=[2];
[As,WeightCols,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible]=...
SAOptColRCSym3DiamElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([5:9]',:),...
loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao3Cols,0,1);

bestAbi3=Diam3.^2*pi/4;

bestAbC1=sum(Nb3Cols.*bestAbi3);
bestAbTB1=sum(2*Nb3Cols.*bestAbi3);
bestAbLR1=sum(2*Nb3Cols.*bestAbi3);

YTest=[bestAbC1,bestAbTB1,bestAbLR1];

Mux=loadConditions(1,3);
Muy=loadConditions(1,4);
alpha=rad2deg(atan(Mux/Muy));
if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
    gamma=(90-alpha)+180;
elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
    gamma=90-alpha; % This is the angle for the section to be rotated at
                    % so that the resultant moment of Mx and My is now Mx'
end

if bestAbC1>0
    CoordCorners=[0.5*b 0.5*h;
                 0.5*b -0.5*h;
                 -0.5*b -0.5*h;
                 -0.5*b 0.5*h];
    
    PlotUniAxRecSecRebarCols(CoordCorners,loadConditions,bestDiagram,...
                    bestDistrRebar,b,h,bestlistDiamRebar,...
                    gamma,2,nColumn)
end

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramCols,...
rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecSym3Diam...
(b,h,loadConditions,Diam3,80,fy,fcu,fy/0.00217,4,Nb3Cols(2),Nb3Cols(3),...
bestDistrRebar);


function [adjacency,features] = preprocessData(adjacencyData,...
                                                        XData)
    
    [adjacency, features] = preprocessPredictors(adjacencyData,XData);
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

function Y = modelHAN(parameters,X,A,numHeads,training,classRDP)
    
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
    Z5 = SelectiveDropout(Z5, 0.4, training, nodesignal);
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


function ANorm = normalizeAdjacency(A)

% Add self connections to adjacency matrix.
A = A + speye(size(A));

% Compute inverse square root of degree.
degree = sum(A, 2);
degreeInvSqrt = sparse(sqrt(1./degree));

% Normalize adjacency matrix.
ANorm = diag(degreeInvSqrt) * A * diag(degreeInvSqrt);

end

function [nodeSignals, classRDP] = RebarClass_CA_ColsRec3DSym(X, AsGNN, ...
    muX, sigsqX,modelPath)
    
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


function [adjacencyDataTest,ATest,XTest]=...
    dataTestHAN(X,idxTest,adjacency,numNodesGNN,classRDP)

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

% feature data
DataXTest = DataX(:,:,idxTest);

% Test partition
[ATest,XTest] = preprocessData(adjacencyDataTest,DataXTest);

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
    if classRDP(i,1)==1
        muX=muXClass1;
        sigsqX=sigsqXClass1;
    elseif classRDP(i,1)==2
        muX=muXClass2;
        sigsqX=sigsqXClass2;
    elseif classRDP(i,1)==3
        muX=muXClass3;
        sigsqX=sigsqXClass3;
    end

    XTest(i1:i2,:) = (XTest(i1:i2,:) - muX)./sqrt(sigsqX);
end

XTest = dlarray(XTest);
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

    muX=[449301.993832548,...
        34.7413067863152,...
        27.9970555243971,...
        -1081961.02075154,...
        191.227565900168,...
        203976986.425617];

    sigsqX=[145991927226.694,...
           50.2801053029679,...
           157.341971139375,...
           579935661547.387,...
           12678.7475687809,...
           4.03889506832748e+16];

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
function [XTestPIGNN,ATest,dataAsTest]=...
    preprocessClassData(DR,AsoPlainGNN,classRDP)
    %% Preprocess data 
    
    X = DR(:,1:9);
    n=length(DR(:,1));
    
    j = 0;
    AsGNN = [];
    for j=1:n
    
        j1 = (j-1)*3+1;
        j2 = j*3;
        AsGNN(1,j)=sum(AsoPlainGNN(j1:j2,1));
    end
    % If no samples for this class, return empty
    if j == 0
        XTestPIGNN = [];
        ATest = [];
        dataAsTest = [];
        return;
    end
    
    % Update n total samples, in case only a portion of the original size
    % is required
    
    n = size(X,1);
    
    % Get the indeces of training, validation and testing data with function 
    % trainingPartitions attahced in the Function appendix.
    
    idxTest=[1:1:n];

    % Prepare spatial data for training PINN
    
    dataAsTest = AsGNN(1,idxTest);
    
    %% GNN architecture
    elements=[1 2 3;
              2 3 1];
    
    %% Adjacency matrix
    numNodesGNN=3;
    % Adjancency matrix
    adjacency = zeros(numNodesGNN);
    for j = 1:size(elements,2)
        % The following logic specifies each node in an element is connected to
        % each other node in that element.
        nodesForElement = elements(:,j);
        for node = nodesForElement
            adjacency(nodesForElement,node) = 1;
        end
    end
    
    
    %% Partition of data
    % Further proceed to partition the data with the random indeces previously 
    % generated.
    %% Gather data
    [adjacencyDataTest,ATest,XTestPIGNN]=dataTestHAN...
      (X,idxTest,adjacency,numNodesGNN,classRDP);
    
end
