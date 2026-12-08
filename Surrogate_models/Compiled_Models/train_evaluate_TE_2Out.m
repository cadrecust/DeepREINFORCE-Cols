function [mse,mae,mre, timeTraining] = train_evaluate_TE_2Out(excelPath, ...
    sheetName, saveDir, seed, doTrain, pltCurves, pltReg)
%TRAIN_EVALUATE_TE_MULTI  Multi-output style tree ensemble (two models for TB and LR).
%   Saving: folder 'TE_2Out', model TE_Multi_{sheetName}
%
%   metrics = train_evaluate_te_multi(...)

if nargin < 4 || isempty(saveDir), saveDir = 'TE_2Out'; end
if nargin < 5, doTrain = false; end
if nargin < 6, pltReg = false; end

rng(seed);
if ~exist(saveDir, 'dir'), mkdir(saveDir); end
nameModel = ['TE_2Out_' sheetName];

T = readtable(excelPath, 'Sheet', sheetName);
df = table2array(T);

[~, y_raw] = build_node_features(df);
y_tb = 0.5*y_raw(:,1) + y_raw(:,2);
y_lr = 0.5*y_raw(:,1) + y_raw(:,3);
Y = [y_tb, y_lr];

b = df(:,1); h = df(:,2); fcu = df(:,3); Pu = df(:,5);
Mx = df(:,8); My = df(:,9);
features = [b./h, 60./h, abs(Pu)./(b.*h.*fcu), ...
            Mx./(b.*h.^2.*fcu), My./(h.*b.^2.*fcu)];
featureNames = {'b_h','h60','Pnorm','Mxh','Myb'};

n = size(features,1);
idx = randperm(n);
nTrain = round(0.7*n);
nVal   = round(0.15*n);
trainIdx = idx(1:nTrain);
valIdx   = idx(nTrain+1:nTrain+nVal);
testIdx  = idx(nTrain+nVal+1:end);

% Progressive curves (if requested)
t1=datetime;
if doTrain
    cyclesList = [10 25 50 75 100];
    trainLoss = zeros(size(cyclesList));
    valLoss   = zeros(size(cyclesList));
    for k = 1:numel(cyclesList)
        mdlTB_k = fitrensemble(features(trainIdx,:), Y(trainIdx,1), ...
            'Method','Bag', 'NumLearningCycles', cyclesList(k));
        mdlLR_k = fitrensemble(features(trainIdx,:), Y(trainIdx,2), ...
            'Method','Bag', 'NumLearningCycles', cyclesList(k));
        pred_tr = [predict(mdlTB_k, features(trainIdx,:)), predict(mdlLR_k, features(trainIdx,:))];
        pred_va = [predict(mdlTB_k, features(valIdx,:)),   predict(mdlLR_k, features(valIdx,:))];
        trainLoss(k) = mean((pred_tr - Y(trainIdx,:)).^2, 'all');
        valLoss(k)   = mean((pred_va - Y(valIdx,:)).^2, 'all');
    end
    if pltCurves
        figure
        plot(cyclesList, trainLoss, '-o', cyclesList, valLoss, '-s', 'LineWidth', 1.5)
        xlabel('Number of trees'); ylabel('MSE')
        legend('Train','Validation'); title('TE Multi – learning curve')
        grid on
    end
end
t2=datetime;
timeTraining=seconds(t2-t1);

% Final models
mdlTB = fitrensemble(features(trainIdx,:), Y(trainIdx,1), ...
    'Method','Bag', 'NumLearningCycles', 100);
mdlLR = fitrensemble(features(trainIdx,:), Y(trainIdx,2), ...
    'Method','Bag', 'NumLearningCycles', 100);

pred = [predict(mdlTB, features(testIdx,:)), predict(mdlLR, features(testIdx,:))];

[mse,mae,mre] = compute_tb_lr_and_total_local(y_tb(testIdx), pred(:,1), y_lr(testIdx), pred(:,2));

% Regression plots
if pltReg
    pastel_gray = [0.663 0.663 0.663];
    pastel_green = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];

    figure
    subplot(1,2,1)
    YAo = y_tb(testIdx); Ypvt = pred(:,1);
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Top-Bottom')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)

    subplot(1,2,2)
    YAo = y_lr(testIdx); Ypvt = pred(:,2);
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Left-Right')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
    axis([0 5100 0 6000])

    figure
    YAo = y_tb(testIdx)+y_lr(testIdx); Ypvt = sum(pred,2);
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R=%.4f',BT(1)),'Y=T','Fit'); title('Total (TB+LR)')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
end

% Save both models in one file
save(fullfile(saveDir, nameModel), 'mdlTB', 'mdlLR', 'featureNames');
fprintf('Saved multi-TE models to %s/%s.mat\n', saveDir, nameModel);
end

function [mse,mae,mre] = compute_tb_lr_and_total_local(y_tb, pred_tb, y_lr, pred_lr)
    [mTBMSE, mTBMAE, mTBMRE]= local_metrics(y_tb, pred_tb);
    [mLRMSE,mLRMAE,mLRMRE] = local_metrics(y_lr, pred_lr);

    [mTotMSE, mTotMAE, mTotMRE]= local_metrics(y_tb+y_lr, pred_tb+pred_lr);

    MSE_TB_LR = mean([mTBMSE mLRMSE]);
    MAE_TB_LR = mean([mTBMAE mLRMAE]);
    MRE_TB_LR = mean([mTBMRE mLRMRE]);

    mse=[mTotMSE,MSE_TB_LR,NaN];
    mae=[mTotMAE,MAE_TB_LR,NaN];
    mre=[mTotMRE,MRE_TB_LR,NaN];
end

function [MSE,MAE,MRE] = local_metrics(y_true, y_pred)
    diff = y_pred(:) - y_true(:);
    MSE = mean(diff.^2);
    MAE = mean(abs(diff));
    MRE = mean(abs(diff) ./ (abs(y_true(:)) + 1e-8));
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
% Local helper – reconstructs the three rebar-group areas from bar counts and diameters.
% Columns: 10=n_corner, 11=n_tb, 12=n_lr, 13=d_corner, 14=d_tb, 15=d_lr
    n = size(df, 1);
    y_raw = zeros(n, 3);
    valid = sum(df(:,10:12), 2) > 0;
    y_raw(valid,1) = df(valid,10) .* df(valid,13).^2 * pi/4;          % corners
    y_raw(valid,2) = 2 * df(valid,11) .* df(valid,14).^2 * pi/4;       % top-bottom
    y_raw(valid,3) = 2 * df(valid,12) .* df(valid,15).^2 * pi/4;       % left-right
    features = [];   % not used by the TE scripts
end
