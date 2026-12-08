function [mse3cases, mae3cases, mre3cases, timeTraining] = ...
    train_test_MLP_2Out_Softmax(EXCEL_FILE, SHEET, DIR_TO_SAVE_MLP, ...
                                seed, doTraining, pltCurves, pltReg)
%TRAIN_TEST_MLP_2OUT_SOFTMAX  Two-stage MLP for biaxial rebar distribution.
%
%   Stage 1 (loaded, NOT retrained): pretrained single-output MLP that
%       predicts the TOTAL reinforcement area.  Loaded via predictMLP from
%       folder MLPDirTotal (default 'MLP') as ['MLP_As_' SHEET '.mat']
%       (as saved by train_test_MLP.m).
%
%   Stage 2 (trained/loaded): 2-output MLP with a SOFTMAX decoder.  It is
%       trained on normalized sharing fractions
%           [As_TB, As_LR] ./ (As_TB + As_LR)
%       so that the two outputs sum to one, and the absolute areas are
%       recovered as  TotalStage1 .* softmax_output.
%       Saved as ['MLP_2Out_Softmax_' SHEET '.mat'] in DIR_TO_SAVE_MLP.
%
%   Returns 3-case vectors (ordered as in train_test_gathan1.m):
%       [Whole-section ; TB+LR (half corners) ; per-group mean]

rng(seed)

if ~exist(DIR_TO_SAVE_MLP, 'dir')
    mkdir(DIR_TO_SAVE_MLP);
end

nameMLP1  = ['MLP_As_' SHEET];              % Stage 1 (pretrained total)
nameMLP2  = ['MLP_2Out_Softmax_' SHEET];    % Stage 2 (this function)
MLPDirTotal = 'MLP';                         % folder used by predictMLP.m

%% ---------------------------------------------------------------------
%  Read data and reproduce the MLP row ordering
%% ---------------------------------------------------------------------
T  = readtable(EXCEL_FILE, 'Sheet', SHEET);
DR1 = table2array(T);
n0  = size(DR1, 1);

idxSubData = ceil(rand(n0, 1) * n0);
DR = DR1(idxSubData, :);
n  = size(DR, 1);

X = DR(:, 1:9);

% Raw rebar areas (same formulas as train_test_MLP_2Out.m)
% columns: 10 = n corners, 13 = d corners ; 11 = n TB, 14 = d TB ;
%          12 = n LR, 15 = d LR
Acorner = DR(:,10).*DR(:,13).^2*pi/4;
ATB     = 2.*DR(:,11).*DR(:,14).^2*pi/4;
ALR     = 2.*DR(:,12).*DR(:,15).^2*pi/4;

AsTB  = 0.5*Acorner + ATB;     % top-bottom (half corners + TB bars)
AsLR  = 0.5*Acorner + ALR;     % left-right (half corners + LR bars)
AsTot = AsTB + AsLR;           % whole section

%% ---------------------------------------------------------------------
%  STAGE 1: load pretrained single-output MLP and predict the TOTAL area
%           via the existing predictMLP helper (no retraining).
%% ---------------------------------------------------------------------
stage1File = fullfile(MLPDirTotal, [nameMLP1 '.mat']);
if ~exist(stage1File, 'file')
    error(['Pretrained Stage-1 MLP not found: %s\n' ...
           'Run train_test_MLP.m first.'], stage1File);
end

% predictMLP handles: loading parameters, building the same 7 features,
% applying scl = (500/fcu)/(b*h), and returning real-scale mm^2 totals.
AsTotPred = predictMLP(X, SHEET, MLPDirTotal);   % N x 1, mm^2
AsTotPred(AsTotPred <= 0) = eps;                 % safety guard

%% ---------------------------------------------------------------------
%  STAGE 2 data: normalized sharing fractions
%% ---------------------------------------------------------------------
valid = AsTot > 0;

fracTB = AsTB(valid) ./ AsTot(valid);
fracLR = AsLR(valid) ./ AsTot(valid);
Frac   = [fracTB, fracLR];

Xv         = X(valid, :);
AsTotV     = AsTot(valid);
AsTBV      = AsTB(valid);
AsLRV      = AsLR(valid);
AsTotPredV = AsTotPred(valid);

[labelsTrain, labelsValidation, labelsTest, ...
 sclTrain, sclValidation, sclTest, ...
 XTrain, XValidation, XTest, ...
 AsTotPredTrain, AsTotPredVal, AsTotPredTest, ...
 AsTBTest, AsLRTest, AsTotTest] = ...
    dataTrainMLP_2Out_Softmax(Xv, Frac, AsTotPredV, AsTBV, AsLRV, AsTotV);

%% ---------------------------------------------------------------------
%  STAGE 2: train (or load) the softmax 2-output MLP
%% ---------------------------------------------------------------------
if doTraining
    parameters = struct;
    numHiddenFeatureMaps1 = 32;
    numHiddenFeatureMaps2 = 32;
    numInputFeatures      = size(XTrain, 2);
    numClasses            = 2;

    parameters.Embedding1.Weights = initializeGlorot( ...
        [numInputFeatures numHiddenFeatureMaps1], ...
        numHiddenFeatureMaps1, numInputFeatures, "double");
    parameters.Embedding1.b = initializeZeros([1, numHiddenFeatureMaps1]);

    parameters.Embedding2.Weights = initializeGlorot( ...
        [numHiddenFeatureMaps1 numHiddenFeatureMaps2], ...
        numHiddenFeatureMaps2, numHiddenFeatureMaps1, "double");
    parameters.Embedding2.b = initializeZeros([1, numHiddenFeatureMaps2]);

    parameters.Decoder1.Weights = initializeGlorot( ...
        [numHiddenFeatureMaps2 numClasses], ...
        numClasses, numHiddenFeatureMaps2, "double");
    parameters.Decoder1.b = initializeZeros([1, numClasses]);

    nbatches          = 4;
    nTrain            = size(XTrain, 1);
    numEpochs         = floor(800 / nbatches);
    initialLearnRate  = 0.02;
    learnRateDecay    = 0.001;
    nBatchTrain       = fix(nTrain / nbatches);

    XTrain      = dlarray(XTrain);
    XValidation = dlarray(XValidation);
    TTrain      = labelsTrain;
    TValidation = labelsValidation;

    dsTrain = cell(nbatches, 2);
    for i = 1:nbatches
        i1 = (i-1)*nBatchTrain + 1;
        i2 = i * nBatchTrain;
        dsTrain{i,1} = XTrain(i1:i2, :);
        dsTrain{i,2} = TTrain(i1:i2, :);
    end

    validationFrequency = 10;
    iteration     = 0;
    epoch         = 0;
    learningRate  = initialLearnRate;
    trailingAvg   = [];
    trailingAvgSq = [];

    if pltCurves
        monitor = trainingProgressMonitor( ...
            Metrics=["TrainingLoss","ValidationLoss"], ...
            Info="Epoch", XLabel="Iteration");
        groupSubPlot(monitor, "Loss", ["TrainingLoss","ValidationLoss"]);
    else
        monitor = [];
    end

    t1 = datetime;
    while epoch < numEpochs && ~(pltCurves && monitor.Stop)
        epoch = epoch + 1;
        for j = 1:nbatches
            iteration = iteration + 1;
            Xb = dsTrain{j,1};
            Tb = dsTrain{j,2};

            [loss, gradients] = dlfeval(@modelLoss, parameters, Xb, Tb);
            [parameters, trailingAvg, trailingAvgSq] = adamupdate( ...
                parameters, gradients, trailingAvg, trailingAvgSq, ...
                iteration, learningRate);

            if pltCurves
                recordMetrics(monitor, iteration, TrainingLoss=loss);
            end

            if iteration == 1 || mod(iteration, validationFrequency) == 0
                YValidation   = modelMLP_softmax(parameters, XValidation);
                lossValidation = mse(YValidation, TValidation, ...
                                     'DataFormat', 'BC');
                if pltCurves
                    recordMetrics(monitor, iteration, ...
                                  ValidationLoss=lossValidation);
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

    t2 = datetime;
    timeTraining = seconds(t2 - t1);
    save(fullfile(DIR_TO_SAVE_MLP, nameMLP2), 'parameters');
else
    timeTraining = 0;
    loaded     = load(fullfile(DIR_TO_SAVE_MLP, [nameMLP2 '.mat']));
    parameters = loaded.parameters;
end

%% ---------------------------------------------------------------------
%  TEST: recover absolute areas = TotalStage1 .* softmax(frac)
%% ---------------------------------------------------------------------
YTestFrac = modelMLP_softmax(parameters, XTest);      % [Ntest x 2], sums to 1
fracTB_pred = extractdata(YTestFrac(:,1));
fracLR_pred = extractdata(YTestFrac(:,2));

AsTB_pred = AsTotPredTest .* fracTB_pred;
AsLR_pred = AsTotPredTest .* fracLR_pred;

Ypred2 = [AsTB_pred, AsLR_pred];
Ytrue2 = [AsTBTest,  AsLRTest];

%% Performance assessment - Per rebar group (TB, LR)
mre_grp = []; mae_grp = [];
YAo1=[]; Ypvt1=[];  YAo2=[]; Ypvt2=[];
for i = 1:size(Ytrue2,1)
    Aopt1 = Ytrue2(i,1); Apred1 = Ypred2(i,1);
    Aopt2 = Ytrue2(i,2); Apred2 = Ypred2(i,2);

    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    [MRE2, MAE2] = computeErrors(Aopt2, Apred2);

    mre_grp = [mre_grp; MRE1; MRE2];
    mae_grp = [mae_grp; MAE1; MAE2];

    YAo1 = [YAo1; Aopt1];  Ypvt1 = [Ypvt1; Apred1];
    YAo2 = [YAo2; Aopt2];  Ypvt2 = [Ypvt2; Apred2];
end
MRE_Group = mean(mre_grp);
MAE_Group = mean(mae_grp);
MSE_Group = mean( (Ypred2(:) - Ytrue2(:)).^2 );

disp('=== MLP_2Out_Softmax ===')
disp('MRE (per rebar group)');        disp(MRE_Group)
disp('MAE (per rebar group, mm^2)');  disp(MAE_Group)
disp('MSE (per rebar group)');        disp(MSE_Group)

%% TB + LR combined (half corners)
mre_tblr = []; mae_tblr = [];
YAo3=[]; Ypvt3=[];  YAo4=[]; Ypvt4=[];
for i = 1:size(Ytrue2,1)
    Aopt1 = Ytrue2(i,1); Apred1 = Ypred2(i,1);
    Aopt2 = Ytrue2(i,2); Apred2 = Ypred2(i,2);

    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    [MRE2, MAE2] = computeErrors(Aopt2, Apred2);

    mre_tblr = [mre_tblr; MRE1; MRE2];
    mae_tblr = [mae_tblr; MAE1; MAE2];

    YAo3 = [YAo3; Aopt1];  Ypvt3 = [Ypvt3; Apred1];
    YAo4 = [YAo4; Aopt2];  Ypvt4 = [Ypvt4; Apred2];
end
MRE_TBLR = mean(mre_tblr);
MAE_TBLR = mean(mae_tblr);
MSE_TBLR = mean( ([Ypred2(:,1)-Ytrue2(:,1); ...
                   Ypred2(:,2)-Ytrue2(:,2)]).^2 );

disp('MRE - TB + LR (half corners)');         disp(MRE_TBLR)
disp('MAE - TB + LR (half corners, mm^2)');   disp(MAE_TBLR)

%% Whole section
mre_tot = []; mae_tot = [];
YAo5=[]; Ypvt5=[];
for i = 1:size(Ytrue2,1)
    Aopt1  = Ytrue2(i,1) + Ytrue2(i,2);
    Apred1 = Ypred2(i,1) + Ypred2(i,2);

    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    mre_tot = [mre_tot; MRE1];
    mae_tot = [mae_tot; MAE1];

    YAo5 = [YAo5; Aopt1];  Ypvt5 = [Ypvt5; Apred1];
end
MRE_Total = mean(mre_tot);
MAE_Total = mean(mae_tot);
MSE_Total = mean( (Ypvt5 - YAo5).^2 );

disp('MRE - Whole section');              disp(MRE_Total)
disp('MAE - Whole section (mm^2)');       disp(MAE_Total)
disp('MSE (real areas)');                 disp(MSE_Total)

mse3cases = [MSE_Total; MSE_TBLR; MSE_Group];
mae3cases = [MAE_Total; MAE_TBLR; MAE_Group];
mre3cases = [MRE_Total; MRE_TBLR; MRE_Group];

%% ---------------------------------------------------------------------
%  Regression plots (optional) -- unchanged
%% ---------------------------------------------------------------------
if pltReg
    pastel_gray   = [0.663 0.663 0.663];
    pastel_green  = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];

    figure(9); clf
    groups = {YAo1, Ypvt1, 'Top-Bottom'; ...
              YAo2, Ypvt2, 'Left-Right'};
    for k = 1:2
        YAo_k  = groups{k,1};
        Ypvt_k = groups{k,2};
        ttl    = groups{k,3};
        bcoef  = MLR2([YAo_k Ypvt_k], 0);
        if bcoef(1) > 1, bcoef(1) = 1/bcoef(1); end
        YPT_k  = bcoef(1).*YAo_k;

        subplot(1,2,k)
        plot([0;YAo_k],[0;Ypvt_k],'o','Color',pastel_gray,'LineWidth',2); hold on
        plot([0;YAo_k],[0;YAo_k],'-','Color',pastel_orange,'LineWidth',2)
        plot([0;YAo_k],[0;YPT_k],'-','Color',pastel_green,'LineWidth',2)
        legend(sprintf('Data R = %.4f', bcoef(1)),'Y=T','Fit')
        xlabel('$Y (mm^2)$','Interpreter','latex')
        ylabel('$\hat{Y} (mm^2)$','Interpreter','latex')
        title({sprintf('True vs Two-Stage MLP: %s', ttl), ...
               'Biaxial reinforcement'}, 'Interpreter','latex')
        grid on
        set(gca,'FontName','Times New Roman','FontSize',16);
    end

    figure(13); clf
    if ~isempty(YAo3)
        bcoef = MLR2([YAo3 Ypvt3],0); if bcoef(1)>1, bcoef(1)=1/bcoef(1); end
        YPT = bcoef(1).*YAo3;
        subplot(1,2,1)
        plot([0;YAo3],[0;Ypvt3],'o','Color',pastel_gray,'LineWidth',2); hold on
        plot([0;YAo3],[0;YAo3],'-','Color',pastel_orange,'LineWidth',2)
        plot([0;YAo3],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
        legend(sprintf('Data R = %.4f',bcoef(1)),'Y=T','Fit')
        xlabel('$Y (mm^2)$','Interpreter','latex')
        ylabel('$\hat{Y} (mm^2)$','Interpreter','latex')
        title({'True vs Two-Stage MLP: Top-Bottom','(half corners + TB)'}, ...
              'Interpreter','latex')
        grid on; set(gca,'FontName','Times New Roman','FontSize',16);
    end
    if ~isempty(YAo4)
        bcoef = MLR2([YAo4 Ypvt4],0); if bcoef(1)>1, bcoef(1)=1/bcoef(1); end
        YPT = bcoef(1).*YAo4;
        subplot(1,2,2)
        plot([0;YAo4],[0;Ypvt4],'o','Color',pastel_gray,'LineWidth',2); hold on
        plot([0;YAo4],[0;YAo4],'-','Color',pastel_orange,'LineWidth',2)
        plot([0;YAo4],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
        legend(sprintf('Data R = %.4f',bcoef(1)),'Y=T','Fit')
        xlabel('$Y (mm^2)$','Interpreter','latex')
        ylabel('$\hat{Y} (mm^2)$','Interpreter','latex')
        title({'True vs Two-Stage MLP: Left-Right','(half corners + LR)'}, ...
              'Interpreter','latex')
        grid on; set(gca,'FontName','Times New Roman','FontSize',16);
        axis([0 5100 0 6000])
    end

    figure(11); clf
    bcoef = MLR2([YAo5 Ypvt5],0); if bcoef(1)>1, bcoef(1)=1/bcoef(1); end
    YPT = bcoef(1).*YAo5;
    plot([0;YAo5],[0;Ypvt5],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo5],[0;YAo5],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo5],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R = %.4f',bcoef(1)),'Y=T','Fit')
    xlabel('$Y$','Interpreter','latex')
    ylabel('$\hat{Y}$','Interpreter','latex')
    title({'True vs Two-Stage MLP','Whole section'},'Interpreter','latex')
    grid on
    set(gca,'FontName','Times New Roman','FontSize',16);
end

end % ===================== main function end =========================


%% =====================================================================
%  LOCAL FUNCTIONS  (unchanged except modelMLP/sigmoid removed from Stage 1
%  usage; they are still needed by modelMLP_softmax)
%% =====================================================================
function Y = modelMLP_softmax(parameters, X)
    Z1 = sigmoid(X * parameters.Embedding1.Weights + parameters.Embedding1.b);
    Z2 = sigmoid(Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b);
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Y  = softmax(Z3, DataFormat="BC");
end

function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x));
end

function [loss, gradients] = modelLoss(parameters, X, T)
    Y      = modelMLP_softmax(parameters, X);
    loss   = mse(Y, T, 'DataFormat', 'BC');
    gradients = dlgradient(loss, parameters);
end

function [labelsTrain, labelsValidation, labelsTest, ...
          sclTrain, sclValidation, sclTest, ...
          XTrain, XValidation, XTest, ...
          AsTotPredTrain, AsTotPredVal, AsTotPredTest, ...
          AsTBTest, AsLRTest, AsTotTest] = ...
          dataTrainMLP_2Out_Softmax(X, Frac, AsTotPred, AsTB, AsLR, AsTot)
    numObservations = size(X, 1);
    [idxTrain, idxValidation, idxTest] = ...
        trainingPartitions(numObservations, [0.7 0.15 0.15]);

    Cc   = 50;
    b    = X(:,1); h = X(:,2); fcu = X(:,3);
    Pu   = X(:,5); Mx = X(:,8); My = X(:,9);
    Pnorm = abs(Pu)./(b.*h.*fcu);
    Mxh   = Mx./(b.*h.^2.*fcu);
    Myb   = My./(h.*b.^2.*fcu);
    features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];

    XTrain      = features(idxTrain,:);
    XValidation = features(idxValidation,:);
    XTest       = features(idxTest,:);

    sclTrain      = (500./fcu(idxTrain))./(b(idxTrain).*h(idxTrain));
    sclValidation = (500./fcu(idxValidation))./(b(idxValidation).*h(idxValidation));
    sclTest       = (500./fcu(idxTest))./(b(idxTest).*h(idxTest));

    labelsTrain      = Frac(idxTrain,:);
    labelsValidation = Frac(idxValidation,:);
    labelsTest       = Frac(idxTest,:);

    AsTotPredTrain = AsTotPred(idxTrain);
    AsTotPredVal   = AsTotPred(idxValidation);
    AsTotPredTest  = AsTotPred(idxTest);

    AsTBTest  = AsTB(idxTest);
    AsLRTest  = AsLR(idxTest);
    AsTotTest = AsTot(idxTest);

    XTest = dlarray(XTest);
end

function weights = initializeGlorot(sz, numOut, numIn, className)
    arguments
        sz
        numOut
        numIn
        className = 'single'
    end
    Z     = 2*rand(sz, className) - 1;
    bound = sqrt(6 / (numIn + numOut));
    weights = dlarray(bound * Z);
end

function parameter = initializeZeros(sz, className)
    arguments
        sz
        className = 'single'
    end
    parameter = dlarray(zeros(sz, className));
end

function varargout = trainingPartitions(numObservations, splits)
    numPartitions = numel(splits);
    varargout     = cell(1, numPartitions);
    idx    = randperm(numObservations);
    idxEnd = 0;
    for i = 1:numPartitions-1
        idxStart = idxEnd + 1;
        idxEnd   = idxStart + floor(splits(i)*numObservations) - 1;
        varargout{i} = idx(idxStart:idxEnd);
    end
    varargout{end} = idx(idxEnd+1:end);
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

function r = BT_of(YAo, Ypvt)
    b = MLR2([YAo Ypvt], 0);
    r = b(1);
    if r > 1, r = 1/r; end
end

function [mre, mae] = computeErrors(Aopt, Apred)
    mae = abs(Aopt - Apred);
    if Aopt > 0
        mre = mae / Aopt;
    else
        if Apred > 0, mre = 1; else, mre = 0; end
    end
    if isdlarray(mre), mre = extractdata(mre); end
    if isdlarray(mae), mae = extractdata(mae); end
end