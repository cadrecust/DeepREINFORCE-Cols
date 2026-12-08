%% Compare_Models.m
% Trains and evaluates all surrogate models across multiple Excel sheets
% and random seeds. Collects MSE / MRE / MAE for three cases:
%   1. Total section
%   2. Top-Bottom + Left-Right (half-corners)
%   3. Per rebar group
% Saves each model + scalers into its own folder under CURRENT_DIR.
% Exports full results and a summary to CSV.

clear; clc;

%% Paths
DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');

CURRENT_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

% Sub-folder names
DIR_XGBOOST     = 'XGBoost_As';
DIR_GATHAN1     = 'GAT_HAN1';   % class-separated
DIR_GATHAN2     = 'GAT_HAN2';   % non-separated
DIR_SEQGAT      = 'SeqGAT';
DIR_TO_SAVE_TwoStaged_MLP='TwoStage_MLP';
DIR_TO_SAVE_PIHAN='PIHAN';

% Full paths
XGBOOST_DIR   = fullfile(CURRENT_DIR, DIR_XGBOOST);
GATHAN1_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN1);
GATHAN2_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN2);
SEQGAT_DIR    = fullfile(CURRENT_DIR, DIR_SEQGAT);
TwoStagedMLP_DIR      = fullfile(CURRENT_DIR, DIR_TO_SAVE_TwoStaged_MLP);
PIHAN_DIR      = fullfile(CURRENT_DIR, DIR_TO_SAVE_PIHAN);

% Create folders if they do not exist
dirsToCreate = {XGBOOST_DIR,GATHAN1_DIR, GATHAN2_DIR, SEQGAT_DIR,PIHAN_DIR};
for d = dirsToCreate
    if ~exist(d{1}, 'dir')
        mkdir(d{1});
    end
end

%% Experiment settings
SEEDS = [42, 123, 2024];
SHEETS = {'N_100','N_500','N_1000'};
N_RUNS   = numel(SEEDS);
N_SHEETS = numel(SHEETS);

doTraining = true;
pltCurves  = false;
pltReg     = false;

%% Results collection
results = table();

%% Main loops
for j = 1:N_SHEETS
    SHEET = SHEETS{j};

    for r = 1:N_RUNS
        seed = SEEDS(r);

        fprintf('\n========== SHEET %s  RUN %d/%d  seed=%d ==========\n', ...
                SHEET, r, N_RUNS, seed);
        
        % ---- Two-staged MLP ----
        [mse, mae, mre, timeTrain] = ...
        train_test_MLP_2Out_Softmax(DATASET_FILE, SHEET, TwoStagedMLP_DIR, ...
                                seed, doTraining, pltCurves, pltReg);

        results = [results; makeRow('MLP-TwoStaged', SHEET, seed, mse, mre, mae, timeTrain)];
        
        % ---- GAT-HAN1 (class-separated) ----
        disp('GAT-HAN1')
        [mse, mre, mae, timeTrain] = train_test_gathan1(DATASET_FILE, SHEET, GATHAN1_DIR, ...
                                             seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('GATHAN1', SHEET, seed, mse, mre, mae, timeTrain)];

        % ---- PIHAN1 (non-separated) ----
        disp('PIHAN1')
        [mse, mre, mae, timeTrain]=train_test_pihan(DATASET_FILE,...
            SHEET,PIHAN_DIR,seed,doTraining,pltCurves,pltReg);
        results = [results; makeRow('PIHAN', SHEET, seed, mse, mre, mae, timeTrain)];
        
        % ---- SeqGAT ----

        disp('SeqGAT')
        [mse, mre, mae, timeTrain] = train_test_seqgat(DATASET_FILE, SHEET, SEQGAT_DIR, ...
                                            seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('SeqGAT', SHEET, seed, mse, mre, mae, timeTrain)];

    end
end

%% Summary (mean over seeds, grouped by model and sheet)
fprintf('\n========== SUMMARY (mean over seeds) ==========\n');

%% Export
timestamp = datestr(now, 'yyyymmdd_HHMMSS');
outFull = fullfile(DATA_DIR, sprintf('results_full_%s.csv', timestamp));

writetable(results, outFull);

fprintf('\nFull results saved to:\n  %s\n', outFull);
fprintf('Models and scalers saved under:\n  %s\n', CURRENT_DIR);

%% Local helper
function row = makeRow(modelName, sheetName, seed, mse, mre, mae, train_time)
    % mse / mre / mae are [Total; TBLR; Group]
    row = table( ...
        string(modelName), string(sheetName), seed, ...
        mse(1), mse(2), mse(3), ...
        mre(1), mre(2), mre(3), ...
        mae(1), mae(2), mae(3), ...
        train_time,...
        'VariableNames', { ...
            'Model','Sheet','Seed', ...
            'MSE_Total','MSE_TBLR','MSE_Group', ...
            'MRE_Total','MRE_TBLR','MRE_Group', ...
            'MAE_Total','MAE_TBLR','MAE_Group','Train_Time'});
end
