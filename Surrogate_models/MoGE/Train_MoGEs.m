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
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_MoHE.xlsx');

CURRENT_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/MoGE';

% Sub-folder names
DIR_XGBOOST     = 'XGBoosts';
DIR_GAT         = 'GATs';
DIR_SEQGAT      = 'SeqGATs';
DIR_GATHAN1     = 'GAT_HAN1s';   % class-separated
DIR_HAN1     = 'HAN1s';   % non-separated

% Full paths
XGBOOST_DIR   = fullfile(CURRENT_DIR, DIR_XGBOOST);
GAT_DIR       = fullfile(CURRENT_DIR, DIR_GAT);
SEQGAT_DIR    = fullfile(CURRENT_DIR, DIR_SEQGAT);
GATHAN1_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN1);
HAN1_DIR   = fullfile(CURRENT_DIR, DIR_HAN1);

% Create folders if they do not exist
dirsToCreate = {XGBOOST_DIR, GAT_DIR, SEQGAT_DIR};
for d = dirsToCreate
    if ~exist(d{1}, 'dir')
        mkdir(d{1});
    end
end

%% Experiment settings
SEEDS = [42];
SHEETS = {'3Db_3000','2Db_3000','1Db_3000'};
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

        % ---- GAT ----
        disp('GAT')
        [mse, mre, mae] = train_test_gat_db(DATASET_FILE, SHEET, GAT_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);

        % ---- SeqGAT ----
        disp('SeqGAT')
        [mse, mre, mae] = train_test_seqgat_db(DATASET_FILE, SHEET, SEQGAT_DIR, ...
                                            seed, doTraining, pltCurves, pltReg);

        % ---- GAT-HAN1 ----
        disp('GAT-HAN1')
        [mse, mre, mae] = train_test_gathan1_db(DATASET_FILE, SHEET, GATHAN1_DIR, ...
                                             seed, doTraining, pltCurves, pltReg);

        % ---- HAN1  ----
        disp('HAN1')
        [mse, mre, mae] = train_test_han1_db(DATASET_FILE, SHEET, HAN1_DIR, ...
                                             seed, doTraining, pltCurves, pltReg);

    end
end

%% Export
fprintf('Models and scalers saved under:\n  %s\n', CURRENT_DIR);

