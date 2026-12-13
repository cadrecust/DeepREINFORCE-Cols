function RebarOptDesignGUI
% REBAROPTDESIGNGUI - Practical GUI for surrogate-assisted rebar optimization
% design of rectangular concrete columns using MLP, TE, HAN models.
%
% Supports three design preference cases:
% (1) Minimum reinforcement As (no diameter preference)
% (2) Diameter heterogeneity constraint (NDiam = 2 currently supported)
% (3) User-specified diameter combination
%
% Models: MLP, TE, HAN (PPO and SAC to be added later)
%
% Usage: Run this function in MATLAB. Ensure the optimization functions
% (SAOptMLColRCSym3DiamElmLS, SAOptMLColRCSym2DiamElmLS,
% SADesignMLColRCSym3DiamElm, and equivalents for TE/HAN/GNN) and
% prediction functions (predictMLP_2Out, predictTE_2Out, predictHAN1)
% are on the MATLAB path, along with model files.

% Create the main figure
fig = uifigure('Name', 'Rebar Optimization Design for RC Columns', ...
    'Position', [100 30 1100 900], ...
    'Scrollable', 'on', ...
    'Resize', 'on');

% Main grid layout
mainGrid = uigridlayout(fig, [1 2]);
mainGrid.ColumnWidth = {420, '1x'};
mainGrid.RowHeight = {'1x'};
mainGrid.Padding = [10 10 10 10];
mainGrid.ColumnSpacing = 15;

% ========== LEFT PANEL: Inputs ==========
leftPanel = uipanel(mainGrid, 'Title', 'Design Inputs & Preferences', ...
    'FontWeight', 'bold', 'FontSize', 12, ...
    'Scrollable', 'on');                  % <-- ADD THIS
leftGrid = uigridlayout(leftPanel, [40 2]);   % <-- 40, not 34
leftGrid.RowHeight = repmat({22}, 1, 40);

leftPanel.Layout.Row = 1;
leftPanel.Layout.Column = 1;

leftGrid = uigridlayout(leftPanel, [40,2]);
leftGrid.RowHeight = repmat({22}, 1, 40);   % generous

leftGrid = uigridlayout(leftPanel, [34 2]);
leftGrid.RowHeight = repmat({22}, 1, 34);
leftGrid.ColumnWidth = {160, '1x'};
leftGrid.Padding = [8 8 8 8];
leftGrid.RowSpacing = 4;
leftGrid.ColumnSpacing = 8;

row = 1;

% Model selection
uilabel(leftGrid, 'Text', 'AI Model / Agent:', 'FontWeight', 'bold');
modelDD = uidropdown(leftGrid, ...
    'Items', {'PSO', 'SAC agent', 'GNN (HAN)'}, ...
    'Value', 'PSO', ...
    'Tooltip', 'Select the optimizer');
modelDD.Layout.Row = row; modelDD.Layout.Column = 2;
row = row + 1;

% Design case
uilabel(leftGrid, 'Text', 'Design Preference Case:', 'FontWeight', 'bold');
caseDD = uidropdown(leftGrid, ...
    'Items', {'0: Minimum As (no preference)', ...
              '1: Diameter heterogeneity (NDiam)', ...
              '2: Diameter heterogeneity (NDiam)', ...
              '3: Specified diameter combination'}, ...
    'Value', '0: Minimum As (no preference)', ...
    'ValueChangedFcn', @(src,evt) updateCaseVisibility(src, fig));


caseDD.Layout.Row = row; caseDD.Layout.Column = 2;
row = row + 1;

% Diameters for case 3
uilabel(leftGrid, 'Text', 'Diameters (mm) Case 3:');
diam1 = uieditfield(leftGrid, 'numeric', 'Value', 20, 'Enable', 'off', ...
    'Tooltip', 'Corner diameter');
diam1.Layout.Row = row; diam1.Layout.Column = 2;
row = row + 1;
uilabel(leftGrid, 'Text', '');
diam2 = uieditfield(leftGrid, 'numeric', 'Value', 25, 'Enable', 'off', ...
    'Tooltip', 'Top/Bottom diameter');
diam2.Layout.Row = row; diam2.Layout.Column = 2;
row = row + 1;
uilabel(leftGrid, 'Text', '');
diam3 = uieditfield(leftGrid, 'numeric', 'Value', 20, 'Enable', 'off', ...
    'Tooltip', 'Left/Right diameter');
diam3.Layout.Row = row; diam3.Layout.Column = 2;
row = row + 1;

% ========== Force Source Preference ==========
uilabel(leftGrid, 'Text', '--- Force Source ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'Extract from SAP2000?');
forceSourceDD = uidropdown(leftGrid, ...
    'Items', {'No (use existing .mat)', 'Yes (extract from model)'}, ...
    'Value', 'No (use existing .mat)', ...
    'Tooltip', 'Choose whether to extract design forces from a SAP2000 model or use a previously saved .mat file', ...
    'ValueChangedFcn', @(src,evt) updateForceSourceVisibility(src, fig));
forceSourceDD.Layout.Row = row; forceSourceDD.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Forces .mat file:');
matFileField = uieditfield(leftGrid, 'text', ...
    'Value', 'DesignForcesResultsColumns.mat', ...
    'Tooltip', 'Path to the .mat file containing colForces and colData (from SAP2000_ForceExtractor_GUI)');
matFileField.Layout.Row = row; matFileField.Layout.Column = 2;
row = row + 1;

% Browse button for .mat (placed in next row spanning or as separate)
uilabel(leftGrid, 'Text', '');
browseMatBtn = uibutton(leftGrid, 'Text', 'Browse...', ...
    'ButtonPushedFcn', @(src,evt) browseMatFile(fig));
browseMatBtn.Layout.Row = row; browseMatBtn.Layout.Column = 2;
row = row + 1;

% Separator
uilabel(leftGrid, 'Text', '--- Geometry ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'Width b (mm):');
bField = uieditfield(leftGrid, 'numeric', 'Value', 400, 'Limits', [200 1500]);
bField.Layout.Row = row; bField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Height h (mm):');
hField = uieditfield(leftGrid, 'numeric', 'Value', 600, 'Limits', [200 1500]);
hField.Layout.Row = row; hField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Column Height HCol (mm):');
HColField = uieditfield(leftGrid, 'numeric', 'Value', 4000);
HColField.Layout.Row = row; HColField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Cover Ccx (mm):');
CcxField = uieditfield(leftGrid, 'numeric', 'Value', 50);
CcxField.Layout.Row = row; CcxField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Cover Ccy (mm):');
CcyField = uieditfield(leftGrid, 'numeric', 'Value', 50);
CcyField.Layout.Row = row; CcyField.Layout.Column = 2;
row = row + 1;

% Materials
uilabel(leftGrid, 'Text', '--- Materials ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'fcu (MPa):');
fcuField = uieditfield(leftGrid, 'numeric', 'Value', 30, 'Limits', [20 80]);
fcuField.Layout.Row = row; fcuField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'fy (MPa):');
fyField = uieditfield(leftGrid, 'numeric', 'Value', 500, 'Limits', [400 600]);
fyField.Layout.Row = row; fyField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'E (GPa, optional):');
EField = uieditfield(leftGrid, 'numeric', 'Value', 200);
EField.Layout.Row = row; EField.Layout.Column = 2;
row = row + 1;

% Loading
uilabel(leftGrid, 'Text', '--- Loading ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'poc100 (% of Po):');
pocField = uieditfield(leftGrid, 'numeric', 'Value', 20, 'Limits', [0 100]);
pocField.Layout.Row = row; pocField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'ex (mm):');
exField = uieditfield(leftGrid, 'numeric', 'Value', 100);
exField.Layout.Row = row; exField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'ey (mm):');
eyField = uieditfield(leftGrid, 'numeric', 'Value', 50);
eyField.Layout.Row = row; eyField.Layout.Column = 2;
row = row + 1;

% Reinforcement limits
uilabel(leftGrid, 'Text', '--- Reinforcement Limits ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'pmin:');
pminField = uieditfield(leftGrid, 'numeric', 'Value', 0.008, 'Limits', [0.004 0.02]);
pminField.Layout.Row = row; pminField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'pmax:');
pmaxField = uieditfield(leftGrid, 'numeric', 'Value', 0.04, 'Limits', [0.02 0.08]);
pmaxField.Layout.Row = row; pmaxField.Layout.Column = 2;
row = row + 1;

% Available rebars (simplified: show default, editable as text later if needed)
uilabel(leftGrid, 'Text', 'Available Diameters:');
rebarInfo = uilabel(leftGrid, 'Text', '16,20,25,32,40 mm (default)', ...
    'FontAngle', 'italic');
rebarInfo.Layout.Row = row; rebarInfo.Layout.Column = 2;
row = row + 1;

% Run button
runBtn = uibutton(leftGrid, 'Text', 'RUN OPTIMIZATION DESIGN', ...
    'FontWeight', 'bold', 'FontSize', 13, ...
    'BackgroundColor', [0.2 0.6 0.3], ...
    'FontColor', 'white', ...
    'ButtonPushedFcn', @(src,evt) runDesign(fig));
runBtn.Layout.Row = row; runBtn.Layout.Column = [1 2];
row = row + 1;

% Store handles in figure UserData for callbacks
handles = struct();
handles.modelDD = modelDD;
handles.caseDD = caseDD;
handles.diam1 = diam1;
handles.diam2 = diam2;
handles.diam3 = diam3;
handles.forceSourceDD = forceSourceDD;
handles.matFileField = matFileField;
handles.browseMatBtn = browseMatBtn;
handles.bField = bField;
handles.hField = hField;
handles.HColField = HColField;
handles.CcxField = CcxField;
handles.CcyField = CcyField;
handles.fcuField = fcuField;
handles.fyField = fyField;
handles.EField = EField;
handles.pocField = pocField;
handles.exField = exField;
handles.eyField = eyField;
handles.pminField = pminField;
handles.pmaxField = pmaxField;
fig.UserData = handles;

% ========== RIGHT PANEL: Construction + Results ==========
rightPanel = uipanel(mainGrid, 'Title', 'Construction Performances & Results', ...
    'FontWeight', 'bold', 'FontSize', 12);
rightPanel.Layout.Row = 1;
rightPanel.Layout.Column = 2;

rightGrid = uigridlayout(rightPanel, [1 1]);
rightGrid.Padding = [10 10 10 10];

% Tab group for organization
tabGroup = uitabgroup(rightGrid);

% Construction tab
constTab = uitab(tabGroup, 'Title', 'Construction Parameters');
constGrid = uigridlayout(constTab, [14 2]);
constGrid.RowHeight = repmat({25}, 1, 14);
constGrid.ColumnWidth = {180, '1x'};
constGrid.Padding = [10 10 10 10];

uilabel(constGrid, 'Text', 'ucwire:', 'HorizontalAlignment', 'right');
ucwire = uieditfield(constGrid, 'numeric', 'Value', 4.5);
uilabel(constGrid, 'Text', 'uclinks:', 'HorizontalAlignment', 'right');
uclinks = uieditfield(constGrid, 'numeric', 'Value', 5);
uilabel(constGrid, 'Text', 'ucrebar:', 'HorizontalAlignment', 'right');
ucrebar = uieditfield(constGrid, 'numeric', 'Value', 6);
uilabel(constGrid, 'Text', 'ucManGroupSort:', 'HorizontalAlignment', 'right');
ucManGroupSort = uieditfield(constGrid, 'numeric', 'Value', 2930+1197);

uilabel(constGrid, 'Text', 'quantwire:', 'HorizontalAlignment', 'right');
quantwire = uieditfield(constGrid, 'numeric', 'Value', 0.05);
uilabel(constGrid, 'Text', 'quantlinks:', 'HorizontalAlignment', 'right');
quantlinks = uieditfield(constGrid, 'numeric', 'Value', 0.105);
uilabel(constGrid, 'Text', 'ucLorry:', 'HorizontalAlignment', 'right');
ucLorry = uieditfield(constGrid, 'numeric', 'Value', 880);
uilabel(constGrid, 'Text', 'quantLorry:', 'HorizontalAlignment', 'right');
quantLorry = uieditfield(constGrid, 'numeric', 'Value', 0.001);

uilabel(constGrid, 'Text', 'ucManCutBend:', 'HorizontalAlignment', 'right');
ucManCutBend = uieditfield(constGrid, 'numeric', 'Value', 1945);
uilabel(constGrid, 'Text', 'perfManCutBend:', 'HorizontalAlignment', 'right');
perfManCutBend = uieditfield(constGrid, 'numeric', 'Value', 1/600);
uilabel(constGrid, 'Text', 'ucManTyeAssem:', 'HorizontalAlignment', 'right');
ucManTyeAssem = uieditfield(constGrid, 'numeric', 'Value', 2091);
uilabel(constGrid, 'Text', 'perfManTyeAssem:', 'HorizontalAlignment', 'right');
perfManTyeAssem = uieditfield(constGrid, 'numeric', 'Value', 1/200);
uilabel(constGrid, 'Text', 'perfManGroupSort:', 'HorizontalAlignment', 'right');
perfManGroupSort = uieditfield(constGrid, 'numeric', 'Value', 1/2000);

uilabel(constGrid, 'Text', 'ws (steel density):', 'HorizontalAlignment', 'right');
wsField = uieditfield(constGrid, 'numeric', 'Value', 7.85e6);

% Store construction handles
handles.ucwire = ucwire;
handles.uclinks = uclinks;
handles.ucrebar = ucrebar;
handles.quantwire = quantwire;
handles.quantlinks = quantlinks;
handles.ucLorry = ucLorry;
handles.quantLorry = quantLorry;
handles.ucManCutBend = ucManCutBend;
handles.perfManCutBend = perfManCutBend;
handles.ucManTyeAssem = ucManTyeAssem;
handles.perfManTyeAssem = perfManTyeAssem;
handles.wsField = wsField;
handles.ucManGroupSort  = ucManGroupSort;
handles.perfManGroupSort = perfManGroupSort;

fig.UserData = handles;

% Results tab
resTab = uitab(tabGroup, 'Title', 'Results');
resGrid = uigridlayout(resTab, [1 1]);
resultsArea = uitextarea(resGrid, ...
    'Value', {'Ready to run design.', ...
              '', ...
              'Select model and case, enter parameters, then click RUN.', ...
              '', ...
              'Note: Ensure prediction and optimization functions are on path.'}, ...
    'Editable', 'off', ...
    'FontName', 'Consolas', ...
    'FontSize', 11);
handles.resultsArea = resultsArea;

% Rebar Detailing plot tab
detailTab = uitab(tabGroup, 'Title', 'Rebar Detailing');
detailGrid = uigridlayout(detailTab, [1 1]);
detailGrid.Padding = [5 5 5 5];
axDetail = uiaxes(detailGrid);
axDetail.Title.String = 'Optimum Rebar Detailing';
axDetail.XLabel.String = 'Width (mm)';
axDetail.YLabel.String = 'Height (mm)';
axis(axDetail, 'equal');
grid(axDetail, 'on');
handles.axDetail = axDetail;

fig.UserData = handles;

% Initial visibility update
updateCaseVisibility(caseDD, fig);
updateForceSourceVisibility(forceSourceDD, fig);

% Show an example detailing plot on startup
plotRebarDetailing(axDetail, 400, 600, 50, 50, [20 25 20], [4 3 2], []);

end

%% Callback: Update visibility based on design case

function updateCaseVisibility(src, fig)
handles = fig.UserData;
caseStr = src.Value;

isCase3 = contains(caseStr, '3:');

% User-specified diameters only for case 3
handles.diam1.Enable = isCase3;
handles.diam2.Enable = isCase3;
handles.diam3.Enable = isCase3;

end

%% Callback: Update visibility based on force source preference
function updateForceSourceVisibility(src, fig)
handles = fig.UserData;
isUseMat = contains(src.Value, 'No');

handles.matFileField.Enable = isUseMat;
handles.browseMatBtn.Enable = isUseMat;

if isUseMat
    handles.matFileField.Tooltip = 'Path to the .mat file with extracted forces (colForces, colData)';
else
    handles.matFileField.Tooltip = 'Disabled: forces will be extracted from SAP2000 model';
end
end

%% Callback: Browse for .mat file
function browseMatFile(fig)
handles = fig.UserData;
[file, path] = uigetfile('*.mat', 'Select design forces .mat file', handles.matFileField.Value);
if isequal(file, 0)
    return;  % user cancelled
end
handles.matFileField.Value = fullfile(path, file);
end

%% Callback: Run the design
function runDesign(fig)
handles = fig.UserData;
resultsArea = handles.resultsArea;

resultsArea.Value = {'Running ...'};
drawnow;

try
    %% ---- 1. Collect geometry / material / rebar inputs ----
    b      = handles.bField.Value;
    h      = handles.hField.Value;
    HCol   = handles.HColField.Value;
    Ccx    = handles.CcxField.Value;
    Ccy    = handles.CcyField.Value;
    fcu    = handles.fcuField.Value;
    fy     = handles.fyField.Value;
    pmin   = handles.pminField.Value;
    pmax   = handles.pmaxField.Value;
    ws     = handles.wsField.Value;

    % Per-story arrays. For now, replicate the scalar over all stories.
    % TODO: expose per-story b/h/fcu/HCol in the GUI later.
    nStories = 3;  % default; can infer from the .mat file below
    bVec   = repmat(b,    1, nStories);
    hVec   = repmat(h,    1, nStories);
    fcuVec = repmat(fcu,  1, nStories);
    HVec   = repmat(HCol, 1, nStories);

    %% ---- 2. Rebar catalogue ----
    rebarAvailable = [1 6;
                      2 8;
                      3 10;
                      4 12;
                      5 16;
                      6 20;
                      7 25;
                      8 32;
                      9 40];

    %% ---- 3. Construction factors (same as ProcessDesignForces_MSColumns) ----
    ucfactors = buildConstructionFactors(handles);

    %% ---- 4. Load .mat and assemble the per-group tensor ----
    matPath = handles.matFileField.Value;
    if ~exist(matPath, 'file')
        uialert(fig, sprintf('Forces file not found:\n%s', matPath), ...
                'File not found');
        resultsArea.Value = {'ERROR: forces .mat file not found.'};
        return;
    end

    [groupings, tensors] = ProcessDesignForcesByGroup({matPath});

    nGroups = numel(tensors);

    %% ---- 5. Loop over column groups ----
    engineName = handles.modelDD.Value;
    engineKey  = lower(strtrim(engineName));
    caseStr = handles.caseDD.Value;
    if     contains(caseStr, '0:')
        NDbPreferences = 0;        % Minimum As, no diameter preference
    elseif contains(caseStr, '1:')
        NDbPreferences = 1;        % Diameter heterogeneity, ==1 distinct diam
    elseif contains(caseStr, '2:')
        NDbPreferences = 2;        % Diameter heterogeneity, <=2 distinct diam
    elseif contains(caseStr, '3:')
        NDbPreferences = [];       % Specified diameter combination ? handled separately
    else
        error('Unknown design preference case: "%s"', caseStr);
    end
    if isempty(NDbPreferences)
        uialert(fig, ['Case 3 (user-specified diameter combination) ' ...
                      'is not yet wired to the optimizer. ' ...
                      'Falling back to case 2 (<=2 diam).'], ...
                'Case 3 not yet implemented');
        NDbPreferences = 2;
    end
    allResults = cell(1, nGroups);
    summaryLines = {sprintf('Engine: %s  |  Groups: %d', engineName, nGroups), ''};

    for g = 1:nGroups
        % --- Stack (nLoads, 4, nStories, nLines) ? (nLoads*nLines, 4, nStories) ---
        L = tensors{g};
        [nL, ~, nS, nLn] = size(L);
        nStories_g = nS;

        Lstacked = zeros(nL*nLn, 4, nS);
        for k = 1:nLn
            Lstacked((k-1)*nL + (1:nL), :, :) = L(:,:,:,k);
        end

        % --- Build per-story geometry vectors matching nStories_g ---
        b_g   = bVec(1:min(end,nStories_g));
        h_g   = hVec(1:min(end,nStories_g));
        fcu_g = fcuVec(1:min(end,nStories_g));
        H_g   = HVec(1:min(end,nStories_g));
        if numel(b_g) < nStories_g
            b_g   = repmat(b_g(1),   1, nStories_g);
            h_g   = repmat(h_g(1),   1, nStories_g);
            fcu_g = repmat(fcu_g(1), 1, nStories_g);
            H_g   = repmat(H_g(1),   1, nStories_g);
        end

        % --- Common plotting / figure settings ---
        nfigs = [2, 3, 4];

        % --- Dispatch ---
        fprintf('\n===== GROUP %d / %d =====\n', g, nGroups);
        fprintf('  nLoads=%d  nStories=%d  nLines=%d\n', nL, nS, nLn);

        switch engineKey
            case 'pso'
                % PSO signature: (b, h, fcu, Ccx, Ccy, fy, rebarAvail, loadCond,
                %                 pmin, pmax, HCols, ws, ucfactors,
                %                 nloadsAgent, NDbPreferences, nfigs)
                %NDbPreferences = [0, 1, 2];   % default: <=3 diam, 1 diam, <=2 diam
                [minTotalWeight, WeightCols, minAsRebarCols, Diam3, Nb3Cols, ...
                 CSrebarCols, SeqCostRebar, CostRebarCols, NAxyCols, MrCols, ...
                 PrCols, StrcEffCols, diagOptCols, distrRebarSecs, ...
                 barDiamList, RebarLowCol2Cut] = ...
                    OptimDesignMSColPRCSym3DiamPSO( ...
                        b_g, h_g, fcu_g, Ccx, Ccy, fy, ...
                        rebarAvailable(5:end, :), ...   % 16 mm and up
                        Lstacked, pmin, pmax, H_g, ws, ucfactors, ...
                        1, [1,2,3], nfigs);

            case 'sac agent'
                %NDbPreferences = [0, 1, 2];
                nloadsAgent    = 2;
                [minTotalWeight, WeightCols, minAsRebarCols, Diam3, Nb3Cols, ...
                 CSrebarCols, SeqCostRebar, CostRebarCols, NAxyCols, MrCols, ...
                 PrCols, StrcEffCols, diagOptCols, distrRebarSecs, ...
                 barDiamList, RebarLowCol2Cut] = ...
                    OptimDesignMSColPRCSym3DiamAgent( ...
                        b_g, h_g, fcu_g, [Ccx, Ccy], fy, ...
                        rebarAvailable(4:end, :), ...   % 12 mm and up
                        Lstacked, pmin, pmax, H_g, ws, ucfactors, ...
                        nloadsAgent, NDbPreferences, 1, [1,2,3], nfigs);

            case 'gnn (han)'
                %NDbPreferences = [0, 1, 2];
                [minTotalWeight, WeightCols, minAsRebarCols, Diam3, Nb3Cols, ...
                 CSrebarCols, SeqCostRebar, CostRebarCols, NAxyCols, MrCols, ...
                 PrCols, StrcEffCols, diagOptCols, distrRebarSecs, ...
                 barDiamList, RebarLowCol2Cut] = ...
                    OptimDesignMSColPRCSym3DiamGNN( ...
                        b_g, h_g, fcu_g, [Ccx, Ccy], fy, ...
                        rebarAvailable(5:end, :), ...   % 16 mm and up
                        Lstacked, pmin, pmax, H_g, ws, ucfactors, ...
                        NDbPreferences, 1, [1,2,3], nfigs);

            otherwise
                error('Unknown engine "%s".', engineName);
        end

        % --- Store results per group ---
        allResults{g} = struct( ...
            'minTotalWeight',  minTotalWeight, ...
            'WeightCols',      {WeightCols}, ...
            'minAsRebarCols',  minAsRebarCols, ...
            'Diam3',           Diam3, ...
            'Nb3Cols',         Nb3Cols, ...
            'CSrebarCols',     CSrebarCols, ...
            'CostRebarCols',   CostRebarCols, ...
            'StrcEffCols',     StrcEffCols, ...
            'distrRebarSecs',  {distrRebarSecs}, ...
            'nLoads',          nL*nLn, ...
            'nStories',        nS);

        % --- Append to summary ---
        summaryLines{end+1} = sprintf('Group %d:  weight = %.1f kg  |  As = %.0f mm^2  |  diam = %s', ...
            g, minTotalWeight, sum(minAsRebarCols(:)), mat2str(Diam3)); %#ok<AGROW>
        summaryLines{end+1} = sprintf('           N bars = %s   |  cost = %.1f', ...
            mat2str(Nb3Cols), sum(CostRebarCols(:)));                   %#ok<AGROW>
        summaryLines{end+1} = '';                                       %#ok<AGROW>

        % --- Plot detailing for the first group only (avoid figure spam) ---
        if g == 1 && ~isempty(Diam3) && ~isempty(Nb3Cols)
            try
                plotRebarDetailing(handles.axDetail, ...
                    b_g(1), h_g(1), Ccx, Ccy, Diam3, Nb3Cols, distrRebarSecs{1});
            catch
                % plotting is cosmetic — don't fail the run if it hiccups
            end
        end
    end

    %% ---- 6. Display summary ----
    summaryLines{end+1} = '===== DONE =====';
    resultsArea.Value = summaryLines;

    % Stash full results for downstream exploration
    fig.UserData.lastResults = allResults;

catch ME
    resultsArea.Value = { ...
        ['ERROR: ' ME.message], ...
        '', ...
        'Stack:'};
    for s = 1:min(numel(ME.stack), 5)
        resultsArea.Value{end+1} = sprintf('  %s (line %d)', ...
            ME.stack(s).name, ME.stack(s).line); %#ok<AGROW>
    end
    uialert(fig, ME.message, 'Run failed');
end
end

%% Plot optimum rebar detailing
function plotRebarDetailing(ax, b, h, Ccx, Ccy, Diam3, Nb3Cols, ~)
% PLOTRBARDETAILING Visualizes the rectangular column cross-section
% and the optimum rebar layout (corners + faces).
%
% Diam3    : [dc, d_tb, d_lr] diameters in mm (corner, top/bottom, left/right)
% Nb3Cols  : [Nc, N_tb, N_lr] number of bars (corners usually 1 or 4 shared)
%
% This is a schematic. Adjust the placement logic to match the exact
% distribution returned by your SAOpt*/SADesign* functions (e.g. using
% bestDistrRebar or sepRebarXY when available).

cla(ax);
hold(ax, 'on');

% Concrete section
rectangle(ax, 'Position', [0 0 b h], 'FaceColor', [0.85 0.85 0.85], ...
    'EdgeColor', 'k', 'LineWidth', 1.5);

% Cover rectangle (inner core)
if Ccx > 0 && Ccy > 0
    rectangle(ax, 'Position', [Ccx Ccy b-2*Ccx h-2*Ccy], ...
        'EdgeColor', [0.6 0.6 0.6], 'LineStyle', '--');
end

% Default diameters if not provided
if nargin < 5 || isempty(Diam3)
    Diam3 = [20 25 20];
end
if nargin < 6 || isempty(Nb3Cols)
    Nb3Cols = [4 3 2];   % example: 4 corners, 3 on T/B faces, 2 on L/R faces
end

dc  = Diam3(1);
dtb = Diam3(2);
dlr = Diam3(3);
Nc  = max(1, round(Nb3Cols(1)));
Ntb = max(0, round(Nb3Cols(2)));
Nlr = max(0, round(Nb3Cols(3)));

% Color scheme
colCorner = [0.85 0.2 0.2];
colTB     = [0.2 0.4 0.8];
colLR     = [0.1 0.6 0.3];

% --- Corner bars (always 4, or according to Nc) ---
cornerPos = [Ccx+dc/2,          Ccy+dc/2;
             b-Ccx-dc/2,        Ccy+dc/2;
             b-Ccx-dc/2,        h-Ccy-dc/2;
             Ccx+dc/2,          h-Ccy-dc/2];
for k = 1:min(4, Nc)
    plot(ax, cornerPos(k,1), cornerPos(k,2), 'o', ...
        'MarkerSize', max(8, dc/2), ...
        'MarkerFaceColor', colCorner, ...
        'MarkerEdgeColor', 'k');
end

% --- Top & Bottom bars (distributed along width, excluding corners) ---
if Ntb > 0
    xInner = linspace(Ccx + dtb, b - Ccx - dtb, Ntb + 2);
    xInner = xInner(2:end-1);  % drop the two ends (already covered by corners)
    yBot = Ccy + dtb/2;
    yTop = h - Ccy - dtb/2;
    for x = xInner
        plot(ax, x, yBot, 'o', 'MarkerSize', max(7, dtb/2.2), ...
            'MarkerFaceColor', colTB, 'MarkerEdgeColor', 'k');
        plot(ax, x, yTop, 'o', 'MarkerSize', max(7, dtb/2.2), ...
            'MarkerFaceColor', colTB, 'MarkerEdgeColor', 'k');
    end
end

% --- Left & Right bars (distributed along height, excluding corners) ---
if Nlr > 0
    yInner = linspace(Ccy + dlr, h - Ccy - dlr, Nlr + 2);
    yInner = yInner(2:end-1);
    xLeft  = Ccx + dlr/2;
    xRight = b - Ccx - dlr/2;
    for y = yInner
        plot(ax, xLeft,  y, 'o', 'MarkerSize', max(7, dlr/2.2), ...
            'MarkerFaceColor', colLR, 'MarkerEdgeColor', 'k');
        plot(ax, xRight, y, 'o', 'MarkerSize', max(7, dlr/2.2), ...
            'MarkerFaceColor', colLR, 'MarkerEdgeColor', 'k');
    end
end

xlim(ax, [-0.05*b, 1.05*b]);
ylim(ax, [-0.05*h, 1.05*h]);
axis(ax, 'equal');
grid(ax, 'on');
title(ax, sprintf('Optimum Detailing  |  As ? %.0f mm²', ...
    pi/4*(Nc*dc^2 + 2*Ntb*dtb^2 + 2*Nlr*dlr^2)));
hold(ax, 'off');
end
function ucfactors = buildConstructionFactors(handles)
% BUILD CONSTRUCTION FACTORS
%   Same layout as ProcessDesignForces_MSColumns_Ex01.m, populated from
%   the GUI's Construction tab.

    ucRebarMaterials = struct( ...
        'ucwire',         handles.ucwire.Value, ...
        'uclinks',        handles.uclinks.Value, ...
        'ucrebar',        handles.ucrebar.Value, ...
        'ucManCutBend',   handles.ucManCutBend.Value, ...
        'ucManTyeAssem',  handles.ucManTyeAssem.Value, ...
        'ucLorry',        handles.ucLorry.Value, ...
        'ucManGroupSort', handles.ucManGroupSort.Value);

    quantRebar = struct( ...
        'quantwire',  handles.quantwire.Value, ...
        'quantlinks', handles.quantlinks.Value, ...
        'quantLorry', handles.quantLorry.Value);

    perfManRebar = struct( ...
        'perfManCutBend',   handles.perfManCutBend.Value, ...
        'perfManTyeAssem',  handles.perfManTyeAssem.Value, ...
        'perfManGroupSort', handles.perfManGroupSort.Value);

    ucfactors = struct( ...
        'ucRebarMaterials', ucRebarMaterials, ...
        'quantRebar',       quantRebar, ...
        'perfManRebar',     perfManRebar);
end