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
    'Scrollable', 'on');                  % <--
leftGrid = uigridlayout(leftPanel, [40 2]);   % <--
leftGrid.RowHeight = repmat({22}, 1, 40);

leftPanel.Layout.Row = 1;
leftPanel.Layout.Column = 1;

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

% ========== Optimization target ==========
uilabel(leftGrid, 'Text', '--- Optimization Target ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'Column group to optimize:');
groupField = uieditfield(leftGrid, 'numeric', ...
    'Value', 1, 'Limits', [1 Inf], 'RoundFractionalValues', 'on', ...
    'Tooltip', 'Index of the column group (1-based, as loaded from the .mat file)');
groupField.Layout.Row = row; groupField.Layout.Column = 2;
row = row + 1;

% Separator
uilabel(leftGrid, 'Text', '--- Geometry ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

% ---- Geometry (vectors, one value per story, bottom -> top) ----
uilabel(leftGrid, 'Text', 'b per story (mm):');
bField = uieditfield(leftGrid, 'text', ...
    'Value', '350, 300, 300', ...
    'Tooltip', 'Comma-separated widths per story, bottom to top, e.g. "350, 300, 300"');
bField.Layout.Row = row; bField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'h per story (mm):');
hField = uieditfield(leftGrid, 'text', ...
    'Value', '450, 400, 300', ...
    'Tooltip', 'Comma-separated heights per story, bottom to top');
hField.Layout.Row = row; hField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'HCol per story (mm):');
HColField = uieditfield(leftGrid, 'text', ...
    'Value', '3000, 3000, 3000', ...
    'Tooltip', 'Comma-separated story heights, bottom to top');
HColField.Layout.Row = row; HColField.Layout.Column = 2;
row = row + 1;

% Additional variables
uilabel(leftGrid, 'Text', 'Cover Ccx (mm):');
CcxField = uieditfield(leftGrid, 'numeric', 'Value', 50);
CcxField.Layout.Row = row; CcxField.Layout.Column = 2;
row = row + 1;

uilabel(leftGrid, 'Text', 'Cover Ccy (mm):');
CcyField = uieditfield(leftGrid, 'numeric', 'Value', 50);
CcyField.Layout.Row = row; CcyField.Layout.Column = 2;
row = row + 1;

% -------------Materials--------------%
uilabel(leftGrid, 'Text', '--- Materials ---', 'FontWeight', 'bold');
uilabel(leftGrid, 'Text', '');
row = row + 1;

uilabel(leftGrid, 'Text', 'fcu per story (MPa):');
fcuField = uieditfield(leftGrid, 'text', ...
    'Value', '30, 30, 30', ...
    'Tooltip', 'Comma-separated concrete strengths per story; a single value is broadcast');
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
handles.groupField = groupField;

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
detailGrid = uigridlayout(detailTab, [2 2]);
detailGrid.RowHeight = {40, '1x'};        % <-- thicker control row
detailGrid.ColumnWidth = {'1x', '1x'};
detailGrid.Padding = [5 5 5 5];

% --- Row 1: controls (spanning both columns) ---
ctrlGrid = uigridlayout(detailGrid, [1 4]);
ctrlGrid.Layout.Row = 1; ctrlGrid.Layout.Column = [1 2];
ctrlGrid.ColumnWidth = {110, 60, 120, '1x'};   % label | field | button | spacer
ctrlGrid.RowHeight = {32};                       % <-- taller inner row
ctrlGrid.Padding = [4 4 4 4];
ctrlGrid.RowSpacing = 4;

uilabel(ctrlGrid, 'Text', 'Story No.:', ...
    'FontWeight', 'bold', ...
    'VerticalAlignment', 'center');
storyField = uieditfield(ctrlGrid, 'numeric', ...
    'Value', 1, 'Limits', [1 Inf], 'RoundFractionalValues', 'on', ...
    'FontSize', 11);
visBtn = uibutton(ctrlGrid, 'Text', 'Visualize', ...
    'Enable', 'off', ...
    'FontWeight', 'bold', ...
    'ButtonPushedFcn', @(src,evt) visualizeStory(fig));
uilabel(ctrlGrid, 'Text', '');   % spacer

% --- Row 2: left = section; right = two stacked interaction diagrams ---
% detailGrid is [2 2] with column widths {'1x','1x'} — but we need a
% [2 x 2] sub-grid in the right column to place X-diagram on top of
% the Y-diagram. So build a nested grid for the right column.

% Left column: section plot
axSection = uiaxes(detailGrid);
axSection.Layout.Row = 2; axSection.Layout.Column = 1;
axSection.Title.String = 'Optimum Rebar Detailing';
axSection.XLabel.String = 'Width (mm)';
axSection.YLabel.String = 'Height (mm)';
grid(axSection, 'on');
axSection.DataAspectRatio = [1 1 1];
axSection.PlotBoxAspectRatio = [1 1 1];

% Right column: nested 2x1 grid for two diagrams
diagPanel = uigridlayout(detailGrid, [2 1]);
diagPanel.Layout.Row = 2; diagPanel.Layout.Column = 2;
diagPanel.RowHeight    = {'1x', '1x'};
diagPanel.ColumnWidth  = {'1x'};
diagPanel.Padding      = [0 0 0 0];
diagPanel.RowSpacing   = 4;
diagPanel.BackgroundColor = get(fig, 'Color');

axDiagramX = uiaxes(diagPanel);
axDiagramX.Layout.Row = 1; axDiagramX.Layout.Column = 1;
axDiagramX.Title.String = 'Interaction Diagram — X axis';
axDiagramX.XLabel.String = 'Mux';
axDiagramX.YLabel.String = 'Pu';
grid(axDiagramX, 'on');
axDiagramX.DataAspectRatioMode = 'auto';

axDiagramY = uiaxes(diagPanel);
axDiagramY.Layout.Row = 2; axDiagramY.Layout.Column = 1;
axDiagramY.Title.String = 'Interaction Diagram — Y axis';
axDiagramY.XLabel.String = 'Muy';
axDiagramY.YLabel.String = 'Pu';
grid(axDiagramY, 'on');
axDiagramY.DataAspectRatioMode = 'auto';

handles.storyField = storyField;
handles.visBtn     = visBtn;
handles.axSection  = axSection;
handles.axDiagramX = axDiagramX;
handles.axDiagramY = axDiagramY;
handles.axDetail   = axSection;   % alias

fig.UserData = handles;

% Initial visibility update
updateCaseVisibility(caseDD, fig);
updateForceSourceVisibility(forceSourceDD, fig);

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
        % --- Parse per-story vectors from the text fields ---
    bVec   = parseCSVNumeric(get(handles.bField,    'Value'));
    hVec   = parseCSVNumeric(get(handles.hField,    'Value'));
    fcuVec = parseCSVNumeric(get(handles.fcuField,  'Value'));
    HVec   = parseCSVNumeric(get(handles.HColField, 'Value'));

    if isempty(bVec) || isempty(hVec) || isempty(fcuVec) || isempty(HVec)
        error('b, h, fcu, and HCol must be positive numeric lists.');
    end
    if numel(bVec) ~= numel(hVec) || numel(bVec) ~= numel(HVec)
        error('b, h, HCol must have the same number of stories.');
    end
    if isscalar(fcuVec)
        fcuVec = repmat(fcuVec, 1, numel(bVec));
    elseif numel(fcuVec) ~= numel(bVec)
        error('fcu must be a scalar or the same number of stories as b/h/HCol.');
    end

    nStories = numel(bVec);

    % Scalars (unchanged)
    Ccx  = handles.CcxField.Value;
    Ccy  = handles.CcyField.Value;
    fy   = handles.fyField.Value;
    pmin = handles.pminField.Value;
    pmax = handles.pmaxField.Value;
    ws   = handles.wsField.Value;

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

    % Constructability preference of diameter heterogeneity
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
    g = handles.groupField.Value;
    if g < 1 || g > nGroups
        error('Column group %d out of range [1, %d].', g, nGroups);
    end

    % ---- 5. Process the selected group ----
    L = tensors{g};
    [nL, ~, nS, nLn] = size(L);
    nStories_g = nS - 1;      % <-- your correction: tensor has nStories+1

    Lstacked = zeros(nL*nLn, 4, nS);
    for k = 1:nLn
        Lstacked((k-1)*nL + (1:nL), :, :) = L(:,:,:,k);
    end

    % Per-story geometry: now exactly nStories_g long
    b_g   = bVec;
    h_g   = hVec;
    fcu_g = fcuVec;
    H_g   = HVec;
    if numel(b_g) < nStories_g
        b_g   = repmat(b_g(1),   1, nStories_g);
        h_g   = repmat(h_g(1),   1, nStories_g);
        fcu_g = repmat(fcu_g(1), 1, nStories_g);
        H_g   = repmat(H_g(1),   1, nStories_g);
    end

    %% ---- 5. Loop over column groups ----
    
    % --- Common plotting / figure settings ---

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
                    0, [], []);

        case 'sac agent'
            %NDbPreferences = [0, 1, 2];

            switchPython('/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake/venv/bin/python');
            
            nloadsAgent    = 2;
            [minTotalWeight, WeightCols, minAsRebarCols, Diam3, Nb3Cols, ...
             CSrebarCols, SeqCostRebar, CostRebarCols, NAxyCols, MrCols, ...
             PrCols, StrcEffCols, diagOptCols, distrRebarSecs, ...
             barDiamList, RebarLowCol2Cut] = ...
                OptimDesignMSColPRCSym3DiamAgent( ...
                    b_g, h_g, fcu_g, [Ccx, Ccy], fy, ...
                    rebarAvailable(4:end, :), ...   % 12 mm and up
                    Lstacked, pmin, pmax, H_g, ws, ucfactors, ...
                    nloadsAgent, NDbPreferences, 0, [], []);
            
        case 'gnn (han)'
            switchPython('/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/PhD_Research/i3CE/XGBoost_TestMac/pythonProject1/xgboost_env/bin/python');
            
            %NDbPreferences = [0, 1, 2];
            [minTotalWeight, WeightCols, minAsRebarCols, Diam3, Nb3Cols, ...
             CSrebarCols, SeqCostRebar, CostRebarCols, NAxyCols, MrCols, ...
             PrCols, StrcEffCols, diagOptCols, distrRebarSecs, ...
             barDiamList, RebarLowCol2Cut] = ...
                OptimDesignMSColPRCSym3DiamGNN( ...
                    b_g, h_g, fcu_g, [Ccx, Ccy], fy, ...
                    rebarAvailable(5:end, :), ...   % 16 mm and up
                    Lstacked, pmin, pmax, H_g, ws, ucfactors, ...
                    NDbPreferences, 0, [], []);

        otherwise
            error('Unknown engine "%s".', engineName);
    end
    
    % --- Store results per group ---
    
    allResults = cell(1, nGroups);
    summaryLines = {sprintf('Engine: %s  |  Groups: %d', engineName, nGroups), ''};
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
    summaryLines{end+1} = sprintf('Group %d:  weight = %.1f kg  |  As = %.0f mm2  |  diam = %s', ...
        g, minTotalWeight, sum(minAsRebarCols(:)), mat2str(Diam3)); %#ok<AGROW>
    summaryLines{end+1} = sprintf('           N bars = %s   |  cost = %.1f', ...
        mat2str(Nb3Cols), sum(CostRebarCols(:)));                   %#ok<AGROW>
    summaryLines{end+1} = '';                                       %#ok<AGROW>


    %% ---- 6. Display summary ----
    summaryLines{end+1} = '===== DONE =====';
    resultsArea.Value = summaryLines;

    % Stash full results for downstream exploration
    % ---- Stash everything needed for per-story visualization ----
    vis = struct();
    vis.engine    = engineName;
    vis.b         = b_g;                 % [1 x nStories_g]
    vis.h         = h_g;
    vis.Ccx       = Ccx;
    vis.Ccy       = Ccy;
    vis.rebarAvail= rebarAvailable;
    vis.loadConditions = Lstacked;       % [nLoads_total x 4 x nS]
    vis.bestDiagram    = diagOptCols;    % [nStories_g x 1] cell
    vis.bestDistrRebar = distrRebarSecs; % [nStories_g x 1] cell
    vis.bestListDiamRebar = barDiamList; % [nStories_g x 1] cell
    vis.bestRebarCols  = Nb3Cols;
    vis.bestDiam3      = Diam3;
    vis.nStories       = nStories_g;     % <-- not nS
    vis.feasible       = ~isempty(Diam3) && any(Diam3(:) > 0);

    % ---- Compute biaxial X and Y interaction diagrams per story ----
    nStories_g = numel(b_g);
    vis.bestDiagramX = cell(nStories_g, 1);
    vis.bestDiagramY = cell(nStories_g, 1);
    Es = handles.EField.Value * 1e3;   % GPa -> MPa
    for st = 1:nStories_g
        % Loads for this story, from the per-story slice of loadConditions
        % Lcond is [nLoadsTotal x 4 x nS], dim3 = story.
        % For InteracDiagramsBiaxial3Diam the format is [nLoads x 4]
        % with columns [nLoad, Pu, Mux, Muy]. Take the loads for this story:
        Lstory = Lstacked(:, :, st);                  % [nLoadsTotal x 4]

        % The optimizer may have designed for a subset; use the same
        % distrRebar / barDiamList that the optimizer produced for this
        % story.  distrRebarSecs is a cell array (one per story).
        if iscell(distrRebarSecs)
            dReb = distrRebarSecs{st};
        else
            dReb = distrRebarSecs;                    % safety fallback
        end
        if iscell(barDiamList)
            bDiam = barDiamList{st};
        else
            bDiam = barDiamList;
        end

        % Call the biaxial diagram generator
        [diagAll, ~, ~, ~, ~, ~] = InteracDiagramsBiaxial3Diam( ...
            b_g(st), h_g(st), Ccx, Es, 80, fcu_g(st), ...
            bDiam(:), dReb, Lstory);

        % diagAll = [npts x 3]: column 1 = P (axial), column 2 = Mx, column 3 = My
        vis.bestDiagramX{st} = [diagAll(:,1), diagAll(:,2)];   % [P, Mx] for X diagram
        vis.bestDiagramY{st} = [diagAll(:,1), diagAll(:,3)];   % [P, My] for Y diagram
    end

    fig.UserData.lastResults = allResults;
    fig.UserData.vis = vis;

    % Enable the Visualize button (only now)
    fig.UserData.visBtn.Enable = 'on';
    
    % Auto-show story 1
    handles.storyField.Value = 1;
    visualizeStory(fig);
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

%% Callback: Visualize one story's cross-section + interaction diagram
function visualizeStory(fig)
handles = fig.UserData;
resultsArea = handles.resultsArea;

if ~isfield(fig.UserData, 'vis') || isempty(fig.UserData.vis)
    uialert(fig, 'Run an optimization first.', 'No results yet');
    return;
end

vis = fig.UserData.vis;
if ~vis.feasible
    uialert(fig, 'The last run did not produce a feasible design.', ...
            'No feasible design');
    return;
end

storyId = handles.storyField.Value;
if storyId < 1 || storyId > vis.nStories
    uialert(fig, sprintf('Story id must be between 1 and %d.', vis.nStories), ...
            'Invalid story id');
    return;
end

try
    b     = vis.b(storyId);
    h     = vis.h(storyId);
    Ccx   = vis.Ccx;
    Ccy   = vis.Ccy;
    Lcond = vis.loadConditions;          % [nLoads_total x 4 x nStories]
    
    distrRebar    = vis.bestDistrRebar{storyId};
    barDiamList   = vis.bestListDiamRebar{storyId};
    diagramX      = vis.bestDiagramX{storyId};   % [P, Mx] for X diagram
    diagramY      = vis.bestDiagramY{storyId};   % [P, My] for Y diagram

    % --- Gamma (rotation) — exactly as in OptimDesignMSColPRCSym3DiamAgent ---
    Mux = Lcond(1,3,storyId);
    Muy = Lcond(1,4,storyId);
    alpha = rad2deg(atan(Mux/Muy));
    if (Muy <= 0 && Mux >= 0) || (Muy <= 0 && Mux <= 0)
        gamma = (90 - alpha) + 180;
    elseif (Muy >= 0 && Mux <= 0) || (Muy >= 0 && Mux >= 0)
        gamma = 90 - alpha;
    end

    % --- Cross-section corners ---
    CoordCorners = [ 0.5*b   0.5*h;
                     0.5*b  -0.5*h;
                    -0.5*b  -0.5*h;
                    -0.5*b   0.5*h];

    % --- Draw into the two GUI axes ---
    PlotUniAxRecSecRebarColsUI(handles.axSection, handles.axDiagramX, ...
    handles.axDiagramY, CoordCorners, Lcond, diagramX, diagramY, ...
    distrRebar, b, h, barDiamList, storyId);

    resultsArea.Value = { ...
        sprintf('Visualized story %d (b=%.0f, h=%.0f mm)', storyId, b, h), ...
        sprintf('  bar diam = %s', mat2str(vis.bestDiam3(1, :))), ...
        sprintf('  n bars   = %s', mat2str(vis.bestRebarCols(storyId, :))), ...
        ''};

catch ME
    resultsArea.Value = { ...
        ['ERROR in visualizeStory: ' ME.message], ...
        '', ...
        'Stack:'};
    for s = 1:min(numel(ME.stack), 5)
        resultsArea.Value{end+1} = sprintf('  %s (line %d)', ...
            ME.stack(s).name, ME.stack(s).line); %#ok<AGROW>
    end
    uialert(fig, ME.message, 'Visualization failed');
end
end

%% Plot optimum rebar detailing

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
function PlotUniAxRecSecRebarColsUI(axSection, axDiagX, axDiagY, ...
    CoordCorners, loadConditions, diagramX, diagramY, distrRebar, ...
    b, h, barDiamList, colnum)
% PlotUniAxRecSecRebarColsUI
%   Left axes (axSection): rectangular cross-section with rebar layout
%   Top-right axes (axDiagX): interaction diagram wrt local X-axis
%   Bottom-right axes (axDiagY): interaction diagram wrt local Y-axis
%
%   diagramX, diagramY : [npts x 2] = [P, M] each (from InteracDiagramsBiaxial3Diam)
%   loadConditions     : [nLoads x 4] = [nload, Pu, Mux, Muy]
%   barDiamList        : [nBars x 1] diameters (mm)
%   distrRebar         : [nBars x 2] local [x,y] coordinates

    %% ---- Colors ----
    colFill   = [0.88 0.95 0.88];   % soft green for interaction diagram fill
    colSecFill = [0.97 0.97 0.97];  % soft near-white for section fill
    colCombo  = [0.9 0.1 0.1];      % red for load condition points
    colCurve  = [0 0 0];            % black for the nominal curve

    %% =========================================================
    %% 1. Section plot
    %% =========================================================
    cla(axSection); hold(axSection, 'on');

    % --- Section fill (soft near-white) ---
    xsec = CoordCorners([1:4, 1], 1);
    ysec = CoordCorners([1:4, 1], 2);
    patch(axSection, xsec, ysec, colSecFill, ...
        'EdgeColor', 'k', 'LineWidth', 1.5, ...
        'DisplayName', 'Section');

    % --- Rebar, grouped by diameter ---
    diamList = [6 8 10 12 16 20 25 32 40 50];
    colors = [1 0 0; 0 0 1; 0.494 0.184 0.556; 0 0.7 0.7; 0 0 0; ...
              1 0 1; 0.635 0.078 0.184; 0.85 0.325 0.098; ...
              0.466 0.674 0.188; 0.7 0 1];
    for d = 1:numel(diamList)
        mask = (barDiamList(:) == diamList(d));
        if any(mask)
            plot(axSection, distrRebar(mask,1), distrRebar(mask,2), 'o', ...
                'MarkerFaceColor', colors(d,:), ...
                'MarkerEdgeColor', colors(d,:), ...
                'MarkerSize', 8, ...
                'DisplayName', sprintf('Bar diam: %d mm', diamList(d)));
        end
    end

    xlabel(axSection, 'Width (mm)');
    ylabel(axSection, 'Height (mm)');
    title(axSection, sprintf('Rectangular Column Cross-Section\nMS-Column section %d', colnum));
    axis(axSection, [-(b+20) b+20 -(h+5) h+5]);
    grid(axSection, 'on');
    legend(axSection, 'Location', 'northeast', 'FontSize', 8);
    hold(axSection, 'off');

    %% =========================================================
    %% 2. X-axis interaction diagram (top-right)
    %% =========================================================
    plotInteraction(axDiagX, diagramX, ...
        abs(loadConditions(:,3)), loadConditions(:,2), ...
        colFill, colCurve, colCombo);
    title(axDiagX, sprintf('Interaction diagram — X axis\nSection %d', colnum));
    xlabel(axDiagX, 'Mux');
    ylabel(axDiagX, 'Pu');
    
    %% =========================================================
    %% 3. Y-axis interaction diagram (bottom-right)
    %% =========================================================
    plotInteraction(axDiagY, diagramY, ...
        abs(loadConditions(:,4)), loadConditions(:,2), ...
        colFill, colCurve, colCombo);
    title(axDiagY, sprintf('Interaction diagram — Y axis\nSection %d', colnum));
    xlabel(axDiagY, 'Muy');
    ylabel(axDiagY, 'Pu');
end

% -------------------------------------------------------------------------
function plotInteraction(ax, diagram, Mload, Pload, colFill, colCurve, colCombo)
% PLOTINTERACTION  Draw one interaction diagram with fill, curve, and
% load-condition points.  diagram = [npts x 2] = [P, M] in the local axis.

    cla(ax); hold(ax, 'on');

    P  = diagram(:,1);   % axial
    M  = diagram(:,2);   % moment
    npts = numel(P);

    % --- Soft green fill between the curve and the M=0 axis ---
    patch(ax, [M(:).' fliplr(M(:).')], ...
              [P(:).' fliplr(zeros(size(P)).')], ...
              colFill, 'EdgeColor', 'none', ...
              'DisplayName', 'Nominal');

    % --- Nominal curve ---
    plot(ax, M, P, 'k-', 'LineWidth', 1.5, ...
        'DisplayName', 'Nominal');

    % --- Load condition points (red) ---
    plot(ax, Mload, Pload, 'ro', ...
        'MarkerFaceColor', 'r', 'MarkerEdgeColor', 'r', ...
        'MarkerSize', 7, ...
        'DisplayName', 'Load condition');

    % --- Axes limits ---
        % Union of diagram M-range and load-condition M-range, with 10% margin
    xmin = 0;
    xmax = max([max(M), max(Mload(:))]) * 1.15;
    ymin = min([min(P), min(Pload(:))]);
    ymax = max([max(P), max(Pload(:))]);
    yspan = ymax - ymin;
    if yspan <= 0, yspan = 1; end
    axis(ax, [xmin, xmax, ymin - 0.05*yspan, ymax + 0.05*yspan]);
    
    grid(ax, 'on');
    legend(ax, 'Location', 'northeast', 'FontSize', 8);
    hold(ax, 'off');
end

function v = parseCSVNumeric(str)
    if iscell(str), str = strjoin(str, ','); end
    parts = strsplit(str, ',');
    parts = strtrim(parts);
    parts = parts(~cellfun(@isempty, parts));
    v = zeros(1, numel(parts));
    for k = 1:numel(parts)
        v(k) = str2double(parts{k});
    end
    if any(isnan(v)) || any(v <= 0)
        v = [];
    end
end