function [mse,mre,mae,timeTraining] = train_evaluate_TE(excelPath, sheetName, ...
    saveDir, seed, doTrain, pltCurves, pltReg)
%TRAIN_EVALUATE_TE_TOTAL  Tree ensemble for total rebar area.
%   Saving: folder 'TE', model TE_As_{sheetName}
%
%   metrics = train_evaluate_te_total(excelPath, sheetName, seed, saveDir, pltCurves, pltReg)

if nargin < 4 || isempty(saveDir), saveDir = 'TE'; end
if nargin < 5, doTrain = false; end
if nargin < 6, pltReg = false; end

rng(seed);
if ~exist(saveDir, 'dir'), mkdir(saveDir); end
nameModel = ['TE_As_' sheetName];

T = readtable(excelPath, 'Sheet', sheetName);
df = table2array(T);

[~, y_raw] = build_node_features(df);
y_total = sum(y_raw, 2);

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

% Progressive training for curves (if requested)
t1=datetime;
if doTrain
    cyclesList = [10 25 50 75 100];
    trainLoss = zeros(size(cyclesList));
    valLoss   = zeros(size(cyclesList));
    for k = 1:numel(cyclesList)
        mdl_k = fitrensemble(features(trainIdx,:), y_total(trainIdx), ...
            'Method','Bag', 'NumLearningCycles', cyclesList(k));
        trainLoss(k) = mean((predict(mdl_k, features(trainIdx,:)) - y_total(trainIdx)).^2);
        valLoss(k)   = mean((predict(mdl_k, features(valIdx,:))   - y_total(valIdx)).^2);
    end
    if pltCurves
        figure
        plot(cyclesList, trainLoss, '-o', cyclesList, valLoss, '-s', 'LineWidth', 1.5)
        xlabel('Number of trees'); ylabel('MSE')
        legend('Train','Validation'); title('TE Total – learning curve')
        grid on
    end
end
t2=datetime;
timeTraining=seconds(t2-t1);

% Final model
mdl = fitrensemble(features(trainIdx,:), y_total(trainIdx), ...
    'Method','Bag', 'NumLearningCycles', 100);
pred = predict(mdl, features(testIdx,:));

[MSE_Total,MAE_Total,MRE_Total] = local_metrics(y_total(testIdx), pred);

mse=[MSE_Total,NaN,NaN];
mae=[MAE_Total,NaN,NaN];
mre=[MRE_Total,NaN,NaN];

% Regression plot
if pltReg
    YAo = y_total(testIdx); Ypvt = pred;
    BT = MLR2([YAo Ypvt], 0); YPT = BT(1).*YAo;
    pastel_gray = [0.663 0.663 0.663];
    pastel_green = [0.537 0.812 0.941];
    pastel_orange = [0.992 0.761 0.506];
    figure
    plot([0;YAo],[0;Ypvt],'o','Color',pastel_gray,'LineWidth',2); hold on
    plot([0;YAo],[0;YAo],'-','Color',pastel_orange,'LineWidth',2)
    plot([0;YAo],[0;YPT],'-','Color',pastel_green,'LineWidth',2)
    legend(sprintf('Data R = %.4f', BT(1)), 'Y=T', 'Fit')
    xlabel('$Y$','interpreter','latex'); ylabel('$\hat{Y}$','interpreter','latex')
    title({'True vs TE','Total reinforcement area'},'interpreter','latex')
    grid on; set(gca,'FontName','Times New Roman','FontSize',14)
end

% Save
save(fullfile(saveDir, nameModel), 'mdl', 'featureNames');
fprintf('Saved TE total model to %s/%s.mat\n', saveDir, nameModel);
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
