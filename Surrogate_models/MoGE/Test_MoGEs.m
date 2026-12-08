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
DIR_GATHAN1     = 'GAT_HAN1';   % class-separated
DIR_GATHAN2     = 'GAT_HAN2';   % non-separated

% Full paths
XGBOOST_DIR   = fullfile(CURRENT_DIR, DIR_XGBOOST);
GAT_DIR       = fullfile(CURRENT_DIR, DIR_GAT);
SEQGAT_DIR    = fullfile(CURRENT_DIR, DIR_SEQGAT);
GATHAN1_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN1);
GATHAN2_DIR   = fullfile(CURRENT_DIR, DIR_GATHAN2);

%% Input
X = [];                    % N x 9 real-scale features
weights = [0.2, 0.3, 0.5];  % any positive/negative values; softmax normalizes them

%% GAT
As_pred = predictMoGE_GAT(X, weights);

%% GATHAN1
As_pred = predictMoGE_GATHAN1(X, weights)

%% GATHAN2
As_pred = predictMoGE_GATHAN2(X, weights)

%% SeqGAT
As_pred = predictMoGE_SeqGAT(X, weights)