%% Main script – MATLAB model comparison
% Trains and evaluates models on a single Excel sheet.
% Reports MSE, MAE, MRE on both summed TB+LR errors and on total area.
% Saves each model + scalers into its own folder under DATASET_DIR.

DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');

CURRENT_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

% Sub-folder names
DIR_XGBOOST     = 'XGBoost_As';
DIR_GAT         = 'GAT';
DIR_GCN         = 'GCN';
DIR_HAN1        = 'HAN1';
DIR_HAN2        = 'HAN2';
DIR_GATHAN1     = 'GAT_HAN1';   % class-separated
DIR_GATHAN2     = 'GAT_HAN2';   % non-separated
DIR_SEQGAT      = 'SeqGAT';
DIR_TRANSGAT    = 'TransGAT';
DIR_TE_2Out    = 'TE_2Out';
DIR_TE_Multi    = 'TE_Multi';
DIR_TE    = 'TE';
DIR_MLP_2Out    = 'MLP_2Out';
DIR_MLP_Multi    = 'MLP_Multi';
DIR_MLP    = 'MLP';
DIR_TO_SAVE_TwoStage_TE='TwoStage_TE';
DIR_TO_SAVE_TwoStaged_MLP='TwoStage_MLP';
DIR_TO_SAVE_PIHAN='PIHAN';
DIR_TO_SAVE_PIGAT='PIGAT';

% Full paths
XGBOOST_DIR   = fullfile(CURRENT_DIR, DIR_XGBOOST);
GAT_DIR       = fullfile(CURRENT_DIR, DIR_GAT);
GCN_DIR       = fullfile(CURRENT_DIR, DIR_GCN);
HAN1_DIR      = fullfile(CURRENT_DIR, DIR_HAN1);
HAN2_DIR      = fullfile(CURRENT_DIR, DIR_HAN2);
GATHAN1_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN1);
GATHAN2_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN2);
SEQGAT_DIR    = fullfile(CURRENT_DIR, DIR_SEQGAT);
TRANSGAT_DIR  = fullfile(CURRENT_DIR, DIR_TRANSGAT);
MLP_DIR      = fullfile(CURRENT_DIR, DIR_MLP);
MLP2Out_DIR      = fullfile(CURRENT_DIR, DIR_MLP_2Out);
MLP_Multi_DIR   = fullfile(CURRENT_DIR, DIR_MLP_Multi);
TE_DIR   = fullfile(CURRENT_DIR, DIR_TE);
TE2Out_DIR    = fullfile(CURRENT_DIR, DIR_TE_2Out);
TE_Multi_DIR  = fullfile(CURRENT_DIR, DIR_MLP_Multi);
TwoStagedTE_DIR      = fullfile(CURRENT_DIR, DIR_TO_SAVE_TwoStage_TE);
TwoStagedMLP_DIR      = fullfile(CURRENT_DIR, DIR_TO_SAVE_TwoStaged_MLP);
PIHAN_DIR      = fullfile(CURRENT_DIR, DIR_TO_SAVE_PIHAN);
PIGAT_DIR   = fullfile(CURRENT_DIR, DIR_TO_SAVE_PIGAT);

% Create folders if they do not exist
cellfun(@(d) ~exist(d,'dir') && mkdir(d), ...
    {XGBOOST_DIR, GAT_DIR, GCN_DIR, HAN1_DIR, GATHAN1_DIR,HAN2_DIR, ...
                    GATHAN2_DIR, SEQGAT_DIR,TwoStagedTE_DIR,TwoStagedMLP_DIR,PIHAN_DIR,PIGAT_DIR});

SEEDS = [42];

SHEETS = {'N_100000'};          % 
N_SHEETS=size(SHEETS,2);

N_RUNS = numel(SEEDS);
TrainValPlot = false;
nBatches = 4;

doTraining=true ;
pltCurves=true ;
pltReg=true ;

allResults = {};
for j = 1:N_SHEETS
    for r = 1:N_RUNS
        seed = SEEDS(r);
        SHEET = SHEETS{j};          % changed as needed (N_1000, N_5000, ...)
    
        fprintf('\n========== RUN %d/%d  seed=%d  sheet=%s ==========\n', r, N_RUNS, seed, SHEET);
        %{
        % ---- MLP ----
        disp('MLP')
        [mse, mae, mre, timeTrain] = train_test_MLP(DATASET_FILE, SHEET, MLP_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('MLP', SHEET, seed, mse, mre, mae,timeTrain)];
        
        disp('MLP-2Out')
        [mse, mae, mre, timeTrain] = train_test_MLP_2Out(DATASET_FILE, SHEET, MLP2Out_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('MLP-2Out', SHEET, seed, mse, mre, mae, timeTrain)];

        disp('MLP-Multi')
        [mse, mae, mre, timeTrain] = train_test_MLP_TB_LR(DATASET_FILE, SHEET, MLP_Multi_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('MLP-Multi', SHEET, seed, mse, mre, mae, timeTrain)];


        disp('MLP-TwoStaged')
        [mse, mae, mre, timeTrain] = ...
        train_test_MLP_2Out_Softmax(DATASET_FILE, SHEET, TwoStagedMLP_DIR, ...
                                seed, doTraining, pltCurves, pltReg);

        results = [results; makeRow('MLP-TwoStaged', SHEET, seed, mse, mre, mae, timeTrain)];
        
        % ---- TE ----
        disp('TE')
        [mse, mae, mre, timeTrain] = train_evaluate_TE(DATASET_FILE, SHEET, TE_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('TE', SHEET, seed, mse, mre, mae, timeTrain)];
        
        disp('TE-2Out')
        [mse, mae, mre, timeTrain] = train_evaluate_TE_2Out(DATASET_FILE, SHEET, TE2Out_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('TE-2Out', SHEET, seed, mse, mre, mae, timeTrain)];
        
        disp('TE-Multi')
        [mse, mae, mre, timeTrain] = train_evaluate_TE_Multi(DATASET_FILE, SHEET, TE_Multi_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('TE-Multi', SHEET, seed, mse, mre, mae, timeTrain)];
        
        disp('TE-TwoStaged')
        [mse, mae, mre, timeTrain] = train_evaluate_TE_2Out_Softmax( ...
            DATASET_FILE, SHEET, TwoStagedTE_DIR, seed,doTraining, pltCurves, pltReg);
        
        results = [results; makeRow('TE-TwoStaged', SHEET, seed, mse, mre, mae, timeTrain)];
        %}
        %{
        % ---- GAT ----
        disp('GAT')
        [mse, mre, mae, timeTrain] = train_test_gat(DATASET_FILE, SHEET, GAT_DIR, ...
                                         seed, false, false, false);
        %results = [results; makeRow('GAT', SHEET, seed, mse, mre, mae, timeTrain)];
        
        % ---- GCN ----

        disp('GCN')
        [mse, mre, mae, timeTrain] = train_test_gcn(DATASET_FILE, SHEET, GCN_DIR, ...
                                         seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('GCN', SHEET, seed, mse, mre, mae, timeTrain)];
        
        % ---- HAN1 (non-separated) ----
        %}
        disp('HAN1')
        [mse, mre, mae, timeTrain] = train_test_han1(DATASET_FILE, SHEET, HAN1_DIR, ...
                                          seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('HAN1', SHEET, seed, mse, mre, mae, timeTrain)];
        %{
        % ---- HAN2 (class-separated) ----
        
        disp('HAN2')
        [mse, mre, mae, timeTrain] = train_test_han2(DATASET_FILE, SHEET, HAN2_DIR, ...
                                          seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('HAN2', SHEET, seed, mse, mre, mae, timeTrain)];
        %
        % ---- GAT-HAN1 (class-separated) ----
        disp('GAT-HAN1')
        [mse, mre, mae, timeTrain] = train_test_gathan1(DATASET_FILE, SHEET, GATHAN1_DIR, ...
                                             seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('GATHAN1', SHEET, seed, mse, mre, mae, timeTrain)];

        % ---- GAT-HAN2 (non-separated) ----
        %
        disp('GAT-HAN2')
        [mse, mre, mae, timeTrain] = train_test_gathan2(DATASET_FILE, SHEET, GATHAN2_DIR, ...
                                             seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('GATHAN2', SHEET, seed, mse, mre, mae, timeTrain)];
        %
        % ---- SeqGAT ----

        disp('SeqGAT')
        [mse, mre, mae, timeTrain] = train_test_seqgat(DATASET_FILE, SHEET, SEQGAT_DIR, ...
                                            seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('SeqGAT', SHEET, seed, mse, mre, mae, timeTrain)];

        % ---- TransferGAT ----
        disp('TransGAT')
        [mse, mre, mae, timeTrain] = train_test_transfergat(DATASET_FILE, SHEET, TRANSGAT_DIR, ...
                                                 seed, doTraining, pltCurves, pltReg);
        results = [results; makeRow('TransferGAT', SHEET, seed, mse, mre, mae, timeTrain)];
        
        disp('PIHAN1')
        [mse, mre, mae, timeTrain]=train_test_pihan(DATASET_FILE,...
            SHEET,PIHAN_DIR,seed,doTraining,pltCurves,pltReg);
        results = [results; makeRow('PIHAN', SHEET, seed, mse, mre, mae, timeTrain)];
        
        [mse, mre, mae, timeTrain]=train_test_pigat(DATASET_FILE,...
            SHEET,PIGAT_DIR,seed,doTraining,pltCurves,pltReg);
        results = [results; makeRow('PIGAT', SHEET, seed, mse, mre, mae, timeTrain)];
        %}
    end
end

fprintf('Models and scalers saved in their respective folders under:\n  %s\n', CURRENT_DIR);
