function [mse, mae, mre, timeTraining] = train_evaluate_TE_2Out_Softmax( ...
    excelPath, sheetName, saveDir, seed, doTrain, pltCurves, pltReg)
%TRAIN_EVALUATE_TE_2OUT_SOFTMAX  Two-stage tree ensemble for biaxial rebar.
%
%   Stage 1 (loaded)  : pretrained single-output TE from train_evaluate_TE.m
%                       -> '<teDirTotal>/TE_As_<sheetName>.mat'
%                       predicts the TOTAL reinforcement area.
%   Stage 2 (trained) : two bagged ensembles trained on the sharing
%                       fractions [AsTB, AsLR]./(AsTB+AsLR) (sum to 1).
%                       Absolute areas = TotalStage1 .* fractions.
%                       Saved as '<saveDir>/TE_2Out_Softmax_<sheetName>.mat'
%
%   [mse,mae,mre] = train_evaluate_TE_2Out_Softmax(excelPath, sheetName, ...
%                       saveDir, seed, doTrain, pltCurves, pltReg)
%
%   Outputs are 3-element vectors ordered as in train_test_gathan1.m:
%       [Whole-section ; TB+LR (half corners) ; per-group mean]

if nargin < 3 || isempty(saveDir),  saveDir  = 'TE_2Out'; end
if nargin < 4 || isempty(seed),     seed     = 1;         end
if nargin < 5,                      doTrain  = false;     end
if nargin < 6,                      pltCurves = false;    end
if nargin < 7,                      pltReg    = false;    end

rng(seed);
if ~exist(saveDir, 'dir'), mkdir(saveDir); end

nameModel2 = ['TE_2Out_Softmax_' sheetName];

% ---------------------------------------------------------------------
%  Read data
% ---------------------------------------------------------------------
T  = readtable(excelPath, 'Sheet', sheetName);
df = table2array(T);
n  = size(df, 1);

% Reconstruct the three raw rebar-group areas (same convention as
% train_evaluate_TE_2Out.m)
[~, y_raw] = build_node_features(df);
y_tb  = 0.5*y_raw(:,1) + y_raw(:,2);   % half corners + TB
y_lr  = 0.5*y_raw(:,1) + y_raw(:,3);   % half corners + LR
y_tot = y_tb + y_lr;                   % whole section

% ---------------------------------------------------------------------
%  STAGE 1: load pretrained total TE and predict the TOTAL area
% ---------------------------------------------------------------------
teDirTotal = 'TE';                       % same folder used by predictTE.m
stage1File = fullfile(teDirTotal, ['TE_As_' sheetName '.mat']);
if ~exist(stage1File, 'file')
    error(['Pretrained Stage-1 TE not found: %s\n' ...
           'Run train_evaluate_TE.m first.'], stage1File);
end

% Call via predictTE so feature engineering / scaling exactly match
% Stage 1 training (see predictTE.m).
AsTotPred = predictTE(df(:,1:9), sheetName, teDirTotal);   % N x 1, mm^2

% Guard against non-positive predicted totals (safety)
AsTotPred(AsTotPred <= 0) = eps;

% ---------------------------------------------------------------------
%  STAGE 2 data: normalized sharing fractions
% ---------------------------------------------------------------------
valid = y_tot > 0;

fracTB = y_tb(valid) ./ y_tot(valid);
fracLR = y_lr(valid) ./ y_tot(valid);
Frac   = [fracTB, fracLR];

% Features used by the Stage-2 TE (same 5 features as train_evaluate_TE_2Out)
b   = df(:,1); h = df(:,2); fcu = df(:,3); Pu = df(:,5);
Mx  = df(:,8); My = df(:,9);
featuresFull = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
                Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];
featureNames = {'b_h','h60','Pnorm','Mxh','Myb'};
features = featuresFull(valid, :);

% Keep the absolute Stage-1 totals and labels aligned with the valid rows
AsTotPredV = AsTotPred(valid);
AsTotV     = y_tot(valid);
AsTBV      = y_tb(valid);
AsLRV      = y_lr(valid);

% Train/validation/test split
nv      = size(features, 1);
idx     = randperm(nv);
nTrain  = round(0.7*nv);
nVal    = round(0.15*nv);
trainIdx = idx(1:nTrain);
valIdx   = idx(nTrain+1:nTrain+nVal);
testIdx  = idx(nTrain+nVal+1:end);

% ---------------------------------------------------------------------
%  STAGE 2 training
% ---------------------------------------------------------------------
t1 = datetime;
if doTrain
    if pltCurves
        cyclesList = [10 25 50 75 100];
        trainLoss  = zeros(size(cyclesList));
        valLoss    = zeros(size(cyclesList));
        for k = 1:numel(cyclesList)
            mdlTB_k = fitrensemble(features(trainIdx,:), Frac(trainIdx,1), ...
                'Method','Bag', 'NumLearningCycles', cyclesList(k));
            mdlLR_k = fitrensemble(features(trainIdx,:), Frac(trainIdx,2), ...
                'Method','Bag', 'NumLearningCycles', cyclesList(k));
            pred_tr = [predict(mdlTB_k, features(trainIdx,:)), ...
                       predict(mdlLR_k, features(trainIdx,:))];
            pred_va = [predict(mdlTB_k, features(valIdx,:)),   ...
                       predict(mdlLR_k, features(valIdx,:))];
            trainLoss(k) = mean((pred_tr - Frac(trainIdx,:)).^2, 'all');
            valLoss(k)   = mean((pred_va - Frac(valIdx,:)).^2,   'all');
        end
        figure
        plot(cyclesList, trainLoss, '-o', cyclesList, valLoss, '-s', ...
             'LineWidth', 1.5)
        xlabel('Number of trees'); ylabel('MSE (fractions)')
        legend('Train','Validation')
        title('TE 2Out Softmax – learning curve')
        grid on
    end

    % Final Stage-2 models
    mdlTB = fitrensemble(features(trainIdx,:), Frac(trainIdx,1), ...
        'Method','Bag', 'NumLearningCycles', 100);
    mdlLR = fitrensemble(features(trainIdx,:), Frac(trainIdx,2), ...
        'Method','Bag', 'NumLearningCycles', 100);

    save(fullfile(saveDir, nameModel2), ...
         'mdlTB', 'mdlLR', 'featureNames');
    fprintf('Saved two-stage softmax TE to %s/%s.mat\n', saveDir, nameModel2);
else
    loaded = load(fullfile(saveDir, [nameModel2 '.mat']));
    mdlTB  = loaded.mdlTB;
    mdlLR  = loaded.mdlLR;
end
t2 = datetime;
timeTraining = seconds(t2 - t1);

% ---------------------------------------------------------------------
%  TEST: recover absolute areas = TotalStage1 .* fractions
% ---------------------------------------------------------------------
fracTB_pred = predict(mdlTB, features(testIdx,:));
fracLR_pred = predict(mdlLR, features(testIdx,:));

% Renormalize to be safe (tree outputs are not guaranteed to sum to 1)
fracSum = fracTB_pred + fracLR_pred;
fracSum(fracSum <= 0) = eps;
fracTB_pred = fracTB_pred ./ fracSum;
fracLR_pred = fracLR_pred ./ fracSum;

AsTotPredTest = AsTotPredV(testIdx);
AsTB_pred = AsTotPredTest .* fracTB_pred;
AsLR_pred = AsTotPredTest .* fracLR_pred;

Ypred2 = [AsTB_pred, AsLR_pred];
Ytrue2 = [AsTBV(testIdx), AsLRV(testIdx)];

% ---------------------------------------------------------------------
%  Performance assessment – per rebar group (TB, LR)
% ---------------------------------------------------------------------
mre_grp = []; mae_grp = [];
YAo1=[]; Ypvt1=[];   % TB
YAo2=[]; Ypvt2=[];   % LR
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

disp('=== TE_2Out_Softmax ===')
disp('MRE (per rebar group)');       disp(MRE_Group)
disp('MAE (per rebar group, mm^2)'); disp(MAE_Group)
disp('MSE (per rebar group)');       disp(MSE_Group)

% ---------------------------------------------------------------------
%  TB + LR combined (half corners already baked into y_tb / y_lr)
% ---------------------------------------------------------------------
mre_tblr = []; mae_tblr = [];
YAo3=[]; Ypvt3=[];   % TB
YAo4=[]; Ypvt4=[];   % LR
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

disp('MRE - TB + LR (half corners)');       disp(MRE_TBLR)
disp('MAE - TB + LR (half corners, mm^2)'); disp(MAE_TBLR)

% ---------------------------------------------------------------------
%  Whole section
% ---------------------------------------------------------------------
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

disp('MRE - Whole section');         disp(MRE_Total)
disp('MAE - Whole section (mm^2)');  disp(MAE_Total)
disp('MSE (real areas)');            disp(MSE_Total)

% Collect the three cases (ordered like GATHAN1)
mse = [MSE_Total; MSE_TBLR; MSE_Group];
mae = [MAE_Total; MAE_TBLR; MAE_Group];
mre = [MRE_Total; MRE_TBLR; MRE_Group];

% ---------------------------------------------------------------------
%  Regression plots
% ---------------------------------------------------------------------
if pltReg
    pastel_gray   = [0.663 0.663 0.663];
    pastel_green  = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];

    % --- Per-group figure (TB, LR) ---
    figure(9); clf
    pairs = {YAo1, Ypvt1, 'Top-Bottom';
             YAo2, Ypvt2, 'Left-Right'};
    for k = 1:2
        YAo_k  = pairs{k,1};
        Ypvt_k = pairs{k,2};
        ttl    = pairs{k,3};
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
        title({sprintf('True vs Two-Stage TE: %s', ttl), ...
               'Biaxial reinforcement'}, 'Interpreter','latex')
        grid on
        set(gca,'FontName','Times New Roman','FontSize',16);
    end

    % --- TB + LR combined (half corners) ---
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
        title({'True vs Two-Stage TE: Top-Bottom','(half corners + TB)'}, ...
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
        title({'True vs Two-Stage TE: Left-Right','(half corners + LR)'}, ...
              'Interpreter','latex')
        grid on; set(gca,'FontName','Times New Roman','FontSize',16);
        axis([0 5100 0 6000])
    end

    % --- Whole section ---
    figure(11); clf
    bcoef = MLR2([YAo5 Ypvt5],0); if bcoef(1)>1, bcoef(1)=1/bcoef(1); end
    YPT = bcoef(1).*YAo5;
    plot([0;YAo5],[0;Ypvt5],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo5],[0;YAo5],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo5],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R = %.4f',bcoef(1)),'Y=T','Fit')
    xlabel('$Y$','Interpreter','latex')
    ylabel('$\hat{Y}$','Interpreter','latex')
    title({'True vs Two-Stage TE','Whole section'},'Interpreter','latex')
    grid on
    set(gca,'FontName','Times New Roman','FontSize',16);
end
end % ===================== main function end =========================


%% =====================================================================
%  LOCAL FUNCTIONS
%% =====================================================================
function [MSE,MAE,MRE] = local_metrics(y_true, y_pred)
    diff = y_pred(:) - y_true(:);
    MSE  = mean(diff.^2);
    MAE  = mean(abs(diff));
    MRE  = mean(abs(diff) ./ (abs(y_true(:)) + 1e-8));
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

function [features, y_raw] = build_node_features(df)
% Reconstructs the three rebar-group areas from bar counts and diameters.
% Columns: 10=n_corner, 11=n_tb, 12=n_lr, 13=d_corner, 14=d_tb, 15=d_lr
    n = size(df, 1);
    y_raw = zeros(n, 3);
    valid = sum(df(:,10:12), 2) > 0;
    y_raw(valid,1) = df(valid,10) .* df(valid,13).^2 * pi/4;      % corners
    y_raw(valid,2) = 2 * df(valid,11) .* df(valid,14).^2 * pi/4;   % top-bottom
    y_raw(valid,3) = 2 * df(valid,12) .* df(valid,15).^2 * pi/4;   % left-right
    features = [];   % not used by the TE scripts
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