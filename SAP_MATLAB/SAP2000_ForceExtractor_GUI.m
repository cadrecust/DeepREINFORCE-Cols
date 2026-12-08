function SAP2000_ForceExtractor_GUI()
% SAP2000_FORCEEXTRACTOR_GUI
% GUI front-end for ExtractDesignForcesModelSAP2000.m
%
% Compatible with MATLAB R2017b and later.

% -------------------------------------------------------------------------
% Layout constants
% -------------------------------------------------------------------------
rowH  = 24;
pad   = 6;

logH       = 80;

colLeftX  = 15;
colLeftW  = 470;   % 15 .. 485
colRightX = 500;
colRightW = 485;   % 500 .. 985

fullLblX  = 15;    fullLblW = 200;
fullEditX = 220;   fullEditW = 760;   % 220 .. 980
browseX   = 940;   browseW   = 40;

% -------------------------------------------------------------------------
% Figure
% -------------------------------------------------------------------------
hFig = figure( ...
    'Name',        'SAP2000 Design Force Extractor', ...
    'NumberTitle', 'off', ...
    'MenuBar',     'none', ...
    'ToolBar',     'none', ...
    'Resize',      'on', ...
    'Units',       'pixels', ...
    'Position',    [60 60 1000 680], ...
    'Color',       [0.94 0.94 0.94]);

H = struct();
H.fig = hFig;

% -------------------------------------------------------------------------
% Helper: full-width labelled row
% -------------------------------------------------------------------------
    function hEdit = addRow(y, labelText, defaultText, tipText)
        uicontrol(hFig, 'Style','text', ...
            'String', labelText, ...
            'HorizontalAlignment','left', ...
            'BackgroundColor', get(hFig,'Color'), ...
            'Units','pixels', ...
            'Position',[fullLblX y fullLblW rowH], ...
            'FontSize', 9, 'FontWeight','bold');
        hEdit = uicontrol(hFig, 'Style','edit', ...
            'String', defaultText, ...
            'HorizontalAlignment','left', ...
            'BackgroundColor','w', ...
            'Units','pixels', ...
            'Position',[fullEditX y fullEditW rowH], ...
            'FontSize', 9);
        if nargin >= 4 && ~isempty(tipText)
            set(hEdit, 'TooltipString', tipText);
        end
    end

% -------------------------------------------------------------------------
% Helper: narrow labelled row
% -------------------------------------------------------------------------
    function hEdit = addNarrowRow(y, xLbl, wLbl, xEdt, wEdt, ...
                                  labelText, defaultText, tipText)
        uicontrol(hFig, 'Style','text', ...
            'String', labelText, ...
            'HorizontalAlignment','left', ...
            'BackgroundColor', get(hFig,'Color'), ...
            'Units','pixels', ...
            'Position',[xLbl y wLbl rowH], ...
            'FontSize', 9, 'FontWeight','bold');
        hEdit = uicontrol(hFig, 'Style','edit', ...
            'String', defaultText, ...
            'HorizontalAlignment','left', ...
            'BackgroundColor','w', ...
            'Units','pixels', ...
            'Position',[xEdt y wEdt rowH], ...
            'FontSize', 9);
        if nargin >= 8 && ~isempty(tipText)
            set(hEdit, 'TooltipString', tipText);
        end
    end

% -------------------------------------------------------------------------
% Helper: section header
% -------------------------------------------------------------------------
    function addHeaderX(y, x, w, text)
        uicontrol(hFig, 'Style','text', ...
            'String', text, ...
            'HorizontalAlignment','left', ...
            'BackgroundColor', [0.85 0.90 1.0], ...
            'ForegroundColor', [0 0 0.6], ...
            'FontSize', 10, 'FontWeight','bold', ...
            'Units','pixels', ...
            'Position',[x y w 22]);
    end

    function addHeader(y, text)
        addHeaderX(y, 15, 965, text);
    end

% -------------------------------------------------------------------------
% LAYOUT (top to bottom)
% -------------------------------------------------------------------------
y = 680 - rowH - pad;

% ---- SAP2000 paths ----
addHeader(y, 'SAP2000 Installation Paths'); y = y - rowH - pad;

H.edProgramPath = addRow(y, 'Program Path (SAP2000.exe):', ...
    'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000.exe', ...
    'Full path to SAP2000.exe');
y = y - rowH - pad;

H.edAPIDLLPath = addRow(y, 'API DLL Path (SAP2000v1.dll):', ...
    'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000v1.dll', ...
    'Full path to SAP2000v1.dll');
y = y - rowH - pad;

% ---- Model file ----
addHeader(y, 'Model File'); y = y - rowH - pad;

H.edModelFolder = addRow(y, 'Model Folder:', ...
    'C:\Users\luizv\OneDrive - HKUST Connect\PhD\PhD_Research\SAP2000_BIM\MS_RC_Frame_ShearWall_Ex01\', ...
    'Folder containing the .sdb model file');
uicontrol(hFig,'Style','pushbutton','String','...', ...
    'Units','pixels','Position',[browseX y browseW rowH], ...
    'FontSize',9,'Callback',@onBrowseModelFolder);
y = y - rowH - pad;

H.edModelName = addRow(y, 'Model File Name (.sdb):', ...
    'MS_RC_Frame_ShearWall_Ex01.sdb', ...
    'Name of the .sdb model file (including extension)');
y = y - rowH - pad;

H.chkModelOpen = uicontrol(hFig,'Style','checkbox', ...
    'String','Attach to a running SAP2000 instance (model already open)', ...
    'Value',0, ...
    'BackgroundColor',get(hFig,'Color'), ...
    'Units','pixels','Position',[fullEditX y 660 rowH], ...
    'FontSize',9, ...
    'TooltipString','If checked, the script attaches to an open SAP2000 session instead of starting a new one.');
y = y - rowH - pad;

% ---- Load combination ----
addHeader(y, 'Load Combination'); y = y - rowH - pad;

H.edCombo = addRow(y, 'Load Combination Name(s):', ...
    'COMBO:ULS-1a', ...
    'Comma-separated list, e.g.: COMBO:ULS-1a, COMBO:ULS-1b');
y = y - rowH - pad;

% =========================================================================
% TWO-COLUMN BLOCK: Element Names | Minimum Separations
% =========================================================================
addHeaderX(y, colLeftX,  colLeftW,  'Element Section / Property Names (comma separated)');
addHeaderX(y, colRightX, colRightW, 'Minimum Element Separations (for grouping)');
y = y - rowH - pad;

yLeft  = y;
yRight = y;

% ---------- LEFT: element names ----------
H.edCols = addNarrowRow(yLeft, colLeftX, 90, colLeftX+95, colLeftW-95, ...
    'Columns:', 'COLUMN_450X50', ...
    'Section property names assigned to columns');
yLeft = yLeft - rowH - pad;

H.edWalls = addNarrowRow(yLeft, colLeftX, 90, colLeftX+95, colLeftW-95, ...
    'Walls:', 'WALL_300', ...
    'Area section property names assigned to walls');
yLeft = yLeft - rowH - pad;

H.edBeams = addNarrowRow(yLeft, colLeftX, 90, colLeftX+95, colLeftW-95, ...
    'Beams:', '', ...
    'Section property names assigned to beams. Currently only for record.');
yLeft = yLeft - rowH - pad;

H.edSlabs = addNarrowRow(yLeft, colLeftX, 90, colLeftX+95, colLeftW-95, ...
    'Slabs:', '', ...
    'Area section property names assigned to slabs. Currently only for record.');
yLeft = yLeft - rowH - pad;

% ---------- RIGHT: minimum separations ----------
H.edMinXWalls = addNarrowRow(yRight, colRightX, 200, colRightX+205, 140, ...
    'Min X separation - Walls:', '1500', ...
    'Tolerance to distinguish distinct wall planes in X');
yRight = yRight - rowH - pad;

H.edMinYWalls = addNarrowRow(yRight, colRightX, 200, colRightX+205, 140, ...
    'Min Y separation - Walls:', '1500', ...
    'Tolerance to distinguish distinct wall planes in Y');
yRight = yRight - rowH - pad;

H.edMinXCols  = addNarrowRow(yRight, colRightX, 200, colRightX+205, 140, ...
    'Min X separation - Columns:', '100', ...
    'Tolerance to distinguish distinct column lines in X');
yRight = yRight - rowH - pad;

H.edMinYCols  = addNarrowRow(yRight, colRightX, 200, colRightX+205, 140, ...
    'Min Y separation - Columns:', '100', ...
    'Tolerance to distinguish distinct column lines in Y');
yRight = yRight - rowH - pad;

y = min(yLeft, yRight);

% ---- Story heights (full width) ----
addHeader(y, 'Story Heights (bottom to top)'); y = y - rowH - pad;

H.edStories = addRow(y, 'Story Heights:', ...
    '1x3000, 7x3200, 2x3000', ...
    ['Story heights (bottom to top). ' ...
     'Use either plain values ("2500, 3400, 3200") ' ...
     'or the sequence form ("1x3000, 7x3200, 2x3000"). ' ...
     'Both can be mixed.']);
 
y = y - rowH - pad;

% =========================================================================
% BOTTOM TWO-COLUMN BLOCK: Status/Log (left) | Output File (right)
% =========================================================================
addHeaderX(y, colLeftX,  colLeftW,  'Status / Log');
addHeaderX(y, colRightX, colRightW, 'Output File');
y = y - rowH - pad;

yLog    = y;
yOutTop = y;

% ---------- LEFT: Status / Log ----------
H.txtLog = uicontrol(hFig,'Style','edit', ...
    'String',{'Ready.'}, ...
    'HorizontalAlignment','left', ...
    'BackgroundColor',[1 1 1], ...
    'Max', 2, 'Min', 0, ...
    'Units','pixels','Position',[colLeftX yLog-logH colLeftW logH], ...
    'FontSize',9, ...
    'Enable','inactive');

% ---------- RIGHT: Output File (three rows) ----------
yRight = yOutTop;

H.edOutFolder = addNarrowRow(yRight, colRightX, 80, colRightX+85, 320, ...
    'Folder:', pwd, ...
    'Folder where the results file will be saved');
uicontrol(hFig,'Style','pushbutton','String','...', ...
    'Units','pixels','Position',[colRightX+415 yRight browseW rowH], ...
    'FontSize',9,'Callback',@onBrowseOutFolder);
yRight = yRight - rowH - pad;

H.edOutName = addNarrowRow(yRight, colRightX, 80, colRightX+85, 370, ...
    'Name:', 'DesignForcesResults', ...
    'Base name of the output file, without extension');
yRight = yRight - rowH - pad;

uicontrol(hFig,'Style','text','String','Format:', ...
    'HorizontalAlignment','left', ...
    'BackgroundColor',get(hFig,'Color'), ...
    'Units','pixels','Position',[colRightX yRight 80 rowH], ...
    'FontSize',9,'FontWeight','bold');

H.bgFormat = uibuttongroup('Parent', hFig, ...
    'Units','pixels', ...
    'Position',[colRightX+85 yRight 370 rowH], ...
    'BorderType','none', ...
    'BackgroundColor', get(hFig,'Color'));

H.rbMat = uicontrol(H.bgFormat,'Style','radiobutton', ...
    'String','.mat', 'Value',1, ...
    'BackgroundColor', get(hFig,'Color'), ...
    'Units','pixels','Position',[0 2 80 rowH-4], ...
    'FontSize',9);

H.rbCsv = uicontrol(H.bgFormat,'Style','radiobutton', ...
    'String','.csv', ...
    'BackgroundColor', get(hFig,'Color'), ...
    'Units','pixels','Position',[90 2 80 rowH-4], ...
    'FontSize',9);

H.rbTxt = uicontrol(H.bgFormat,'Style','radiobutton', ...
    'String','.txt', ...
    'BackgroundColor', get(hFig,'Color'), ...
    'Units','pixels','Position',[180 2 80 rowH-4], ...
    'FontSize',9);
yRight = yRight - rowH - pad;

y = min(yLog - logH, yRight);

% =========================================================================
% Bottom buttons (only Extract and Close)
% =========================================================================
H.btnRun = uicontrol(hFig,'Style','pushbutton', ...
    'String','Extract Design Forces', ...
    'FontSize',11,'FontWeight','bold', ...
    'BackgroundColor',[0.30 0.65 0.35], ...
    'ForegroundColor','w', ...
    'Units','pixels','Position',[15 15 300 40], ...
    'Callback',@onRun);

uicontrol(hFig,'Style','pushbutton', ...
    'String','Close', ...
    'FontSize',10, ...
    'BackgroundColor',[0.85 0.35 0.35], ...
    'ForegroundColor','w', ...
    'Units','pixels','Position',[875 15 110 40], ...
    'Callback',@(s,e) close(hFig));

% -------------------------------------------------------------------------
% Callbacks
% -------------------------------------------------------------------------
    function logMsg(msg)
        old = get(H.txtLog,'String');
        if ischar(old), old = {old}; end
        stamp = datestr(now,'HH:MM:SS');
        old{end+1} = sprintf('[%s] %s', stamp, msg);
        set(H.txtLog,'String',old);
        drawnow;
    end

    function onBrowseModelFolder(~,~)
        p = uigetdir(get(H.edModelFolder,'String'), 'Select model folder');
        if ischar(p)
            set(H.edModelFolder,'String',p);
        end
    end

    function onBrowseOutFolder(~,~)
        p = uigetdir(get(H.edOutFolder,'String'), 'Select output folder');
        if ischar(p)
            set(H.edOutFolder,'String',p);
        end
    end

% -------------------------------------------------------------------------
% Main runner
% -------------------------------------------------------------------------
    function onRun(~,~)
        try
            set(H.btnRun,'Enable','off');
            logMsg('===== START =====');

            ProgramPath = strtrim(get(H.edProgramPath,'String'));
            APIDLL_Path = strtrim(get(H.edAPIDLLPath,'String'));
            ModelFolder = strtrim(get(H.edModelFolder,'String'));
            ModelName   = strtrim(get(H.edModelName,'String'));

            if isempty(ModelFolder) || isempty(ModelName)
                errordlg('Please specify model folder and model file name.', ...
                         'Missing input');
                set(H.btnRun,'Enable','on'); return;
            end

            Model_Path = fullfile(ModelFolder, ModelName);
            if exist(Model_Path,'file') ~= 2
                errordlg(sprintf('Model file not found:\n%s', Model_Path), ...
                         'File not found');
                set(H.btnRun,'Enable','on'); return;
            end

            if exist(ProgramPath,'file') ~= 2
                errordlg(sprintf('SAP2000.exe not found:\n%s', ProgramPath), ...
                         'File not found');
                set(H.btnRun,'Enable','on'); return;
            end
            if exist(APIDLL_Path,'file') ~= 2
                errordlg(sprintf('SAP2000v1.dll not found:\n%s', APIDLL_Path), ...
                         'File not found');
                set(H.btnRun,'Enable','on'); return;
            end

            Name_combo    = parseCSVList(get(H.edCombo,'String'));
            Names_columns = parseCSVList(get(H.edCols,'String'));
            Names_walls   = parseCSVList(get(H.edWalls,'String'));
            Names_beams   = parseCSVList(get(H.edBeams,'String'));
            Names_slabs   = parseCSVList(get(H.edSlabs,'String'));

            H_stories = parseStoryHeights(get(H.edStories,'String'));
            if isempty(H_stories)
                errordlg(['Story heights must be a positive numeric list. ' ...
                          'Examples: "2500, 3400, 3200" or "1x3000, 7x3200, 2x3000".'], ...
                         'Invalid input');
                set(H.btnRun,'Enable','on'); return;
            end

            minXsepWalls = str2double(get(H.edMinXWalls,'String'));
            minYsepWalls = str2double(get(H.edMinYWalls,'String'));
            minXsepCols  = str2double(get(H.edMinXCols ,'String'));
            minYsepCols  = str2double(get(H.edMinYCols ,'String'));

            if any(isnan([minXsepWalls minYsepWalls minXsepCols minYsepCols])) ...
                    || any([minXsepWalls minYsepWalls minXsepCols minYsepCols] <= 0)
                errordlg('Minimum separations must be positive numbers.', ...
                         'Invalid input');
                set(H.btnRun,'Enable','on'); return;
            end

            modelOpen = (get(H.chkModelOpen,'Value') == 1);

            OutFolder = strtrim(get(H.edOutFolder,'String'));
            OutName   = strtrim(get(H.edOutName,'String'));
            if isempty(OutFolder) || isempty(OutName)
                errordlg('Please specify output folder and file name.', ...
                         'Missing input');
                set(H.btnRun,'Enable','on'); return;
            end
            if exist(OutFolder,'dir') ~= 7
                errordlg(sprintf('Output folder does not exist:\n%s', OutFolder), ...
                         'Folder not found');
                set(H.btnRun,'Enable','on'); return;
            end

            selObj = get(H.bgFormat,'SelectedObject');
            if     isequal(selObj, H.rbMat), ext = '.mat';
            elseif isequal(selObj, H.rbCsv), ext = '.csv';
            elseif isequal(selObj, H.rbTxt), ext = '.txt';
            else,                            ext = '.mat';
            end

            logMsg(sprintf('Model: %s', Model_Path));
            logMsg(sprintf('Combos: %s', strjoin(Name_combo,', ')));
            logMsg(sprintf('Columns: %s', strjoin(Names_columns,', ')));
            logMsg(sprintf('Walls: %s',   strjoin(Names_walls,', ')));
            if ~isempty(Names_beams)
                logMsg(sprintf('Beams (info only): %s', strjoin(Names_beams,', ')));
            end
            if ~isempty(Names_slabs)
                logMsg(sprintf('Slabs (info only): %s', strjoin(Names_slabs,', ')));
            end
            logMsg(sprintf('Stories: %s', mat2str(H_stories)));
            logMsg(sprintf('modelOpen = %d', modelOpen));
            logMsg(sprintf('Output format: %s', ext));

            if exist('ExtractDesignForcesModelSAP2000','file') ~= 2
                errordlg(['Function ExtractDesignForcesModelSAP2000.m ' ...
                          'not found on MATLAB path.'], 'Function not found');
                set(H.btnRun,'Enable','on'); return;
            end

            logMsg('Calling ExtractDesignForcesModelSAP2000 ...');
            t0 = tic;
            [colForces, wallForces, colData, wallData] = ...
                ExtractDesignForcesModelSAP2000( ...
                    ProgramPath, APIDLL_Path, Model_Path, ...
                    Name_combo, Names_columns, Names_walls, ...
                    H_stories, modelOpen, ...
                    minXsepWalls, minYsepWalls, minXsepCols, minYsepCols);
            tElapsed = toc(t0);
            logMsg(sprintf('Extraction finished in %.1f s.', tElapsed));

            OutFile = fullfile(OutFolder, [OutName ext]);
            switch ext
                case '.mat'
                    save(OutFile, 'colForces','wallForces','colData','wallData');
                case '.csv'
                    writeCSV(OutFile, colForces, wallForces);
                case '.txt'
                    writeTXT(OutFile, colForces, wallForces, ...
                             Name_combo, Model_Path, H_stories);
            end
            logMsg(sprintf('Results written to: %s', OutFile));

            nCols = 0; nWalls = 0;
            if isfield(colForces,'Axial') && ~isempty(colForces.Axial)
                nCols = size(colForces.Axial,1);
            end
            if isfield(wallForces,'F11') && ~isempty(wallForces.F11)
                nWalls = size(wallForces.F11,1);
            end
            logMsg(sprintf('Column groups: %d   Wall groups: %d', nCols, nWalls));
            logMsg('===== DONE =====');

        catch ME
            logMsg(['ERROR: ' ME.message]);
            errordlg(sprintf('Error during extraction:\n\n%s', ME.message), ...
                     'Extraction error');
        end
        set(H.btnRun,'Enable','on');
    end

end % ======================= END OF GUI FUNCTION ==========================


% =========================================================================
% Local helper functions (file-scope)
% =========================================================================

function list = parseCSVList(str)
    if iscell(str), str = strjoin(str, ','); end
    parts = strsplit(str, ',');
    parts = strtrim(parts);
    parts = parts(~cellfun(@isempty, parts));
    list = parts;
end

function v = parseNumericList(str)
    if iscell(str), str = strjoin(str, ','); end
    parts = strsplit(str, ',');
    parts = strtrim(parts);
    parts = parts(~cellfun(@isempty, parts));
    v = zeros(1, numel(parts));
    for k = 1:numel(parts)
        v(k) = str2double(parts{k});
    end
    if any(isnan(v))
        v = [];
    end
end

function writeCSV(OutFile, colForces, wallForces)
    fid = fopen(OutFile, 'w');
    if fid < 0
        error('Could not open %s for writing.', OutFile);
    end
    c = onCleanup(@() fclose(fid));

    fprintf(fid, '# SAP2000 Design Force Extraction Results\n');
    fprintf(fid, '# Generated: %s\n\n', datestr(now));

    fprintf(fid, '## COLUMN FORCES\n');
    fprintf(fid, 'Field,MaxAbsValue,StoryIdx,Xidx,Yidx,FrameNum\n');
    fields = {'Axial','M2','M3','V2','V3'};
    for f = 1:numel(fields)
        fn = fields{f};
        M = colForces.(fn);
        for k = 1:size(M,1)
            fprintf(fid, '%s,%.6g,%.0f,%.0f,%.0f,%.0f\n', ...
                fn, M(k,1), M(k,2), M(k,3), M(k,4), M(k,5));
        end
    end

    fprintf(fid, '\n## WALL FORCES\n');
    fprintf(fid, 'Field,MaxAbsValue,ShellNum,StoryIdx,Xidx,Yidx\n');
    wfields = {'F11','F22','M11','M22'};
    for f = 1:numel(wfields)
        fn = wfields{f};
        M = wallForces.(fn);
        for k = 1:size(M,1)
            fprintf(fid, '%s,%.6g,%.0f,%.0f,%.0f,%.0f\n', ...
                fn, M(k,1), M(k,2), M(k,3), M(k,4), M(k,5));
        end
    end
end

function writeTXT(OutFile, colForces, wallForces, Name_combo, Model_Path, H_stories)
    fid = fopen(OutFile, 'w');
    if fid < 0
        error('Could not open %s for writing.', OutFile);
    end
    c = onCleanup(@() fclose(fid));

    fprintf(fid, '============================================================\n');
    fprintf(fid, ' SAP2000 Design Force Extraction - Report\n');
    fprintf(fid, ' Generated: %s\n', datestr(now));
    fprintf(fid, ' Model:     %s\n', Model_Path);
    fprintf(fid, ' Combos:    %s\n', strjoin(Name_combo, ', '));
    fprintf(fid, ' Stories:   %s\n', mat2str(H_stories));
    fprintf(fid, '============================================================\n\n');

    fprintf(fid, '--- COLUMN FORCES ---\n');
    fprintf(fid, 'Format: [max_abs_value, story_idx, x_idx, y_idx, frame_num]\n\n');
    fields = {'Axial','M2','M3','V2','V3'};
    for f = 1:numel(fields)
        fn = fields{f};
        M = colForces.(fn);
        fprintf(fid, '%s:\n', fn);
        for k = 1:size(M,1)
            fprintf(fid, '  [%12.4f, %3.0f, %3.0f, %3.0f, %6.0f]\n', M(k,:));
        end
        fprintf(fid, '\n');
    end

    fprintf(fid, '--- WALL FORCES ---\n');
    fprintf(fid, 'Format: [max_abs_value, shell_num, story_idx, x_idx, y_idx]\n\n');
    wfields = {'F11','F22','M11','M22'};
    for f = 1:numel(wfields)
        fn = wfields{f};
        M = wallForces.(fn);
        fprintf(fid, '%s:\n', fn);
        for k = 1:size(M,1)
            fprintf(fid, '  [%12.4f, %6.0f, %3.0f, %3.0f, %3.0f]\n', M(k,:));
        end
        fprintf(fid, '\n');
    end
end
function v = parseStoryHeights(str)
% parseStoryHeights  Parse a story-height string into a numeric row vector.
%
% Supports BOTH notations, freely mixed:
%   * Plain comma-separated values:
%       '2500, 3400, 3200'           -> [2500 3400 3200]
%   * Sequence notation 'N x H':
%       '1x3000,7x3200,2x3000'       -> [3000 3200 3200 3200 3200 3200 3200 3000 3000]
%   * Mixed:
%       '3x3500, 2800, 2x4000'       -> [3500 3500 3500 2800 4000 4000]
%
% Notes:
%   * 'x' or 'X' is accepted as the multiplier separator; spaces are ignored.
%   * N must be a positive integer. H must be a positive number.
%   * Returns [] if any token is malformed (so the caller can raise an error).

    if iscell(str), str = strjoin(str, ','); end
    if isempty(strtrim(str))
        v = [];
        return;
    end

    % Remove all whitespace for simplicity
    s = regexprep(str, '\s+', '');

    % Split on commas
    toks = strsplit(s, ',');
    toks = toks(~cellfun(@isempty, toks));
    if isempty(toks)
        v = [];
        return;
    end

    v = [];
    for k = 1:numel(toks)
        tok = toks{k};

        % Match 'NxH' or 'NxH' with optional decimals in H
        m = regexp(tok, '^(\d+)[xX]([0-9]*\.?[0-9]+)$', 'tokens', 'once');
        if ~isempty(m)
            n = str2double(m{1});
            h = str2double(m{2});
            if isnan(n) || isnan(h) || n <= 0 || h <= 0 || n ~= floor(n)
                v = [];  %#ok<AGROW>
                return;
            end
            v = [v, repmat(h, 1, n)];   %#ok<AGROW>
        else
            % Plain numeric entry
            h = str2double(tok);
            if isnan(h) || h <= 0
                v = [];
                return;
            end
            v = [v, h];                 %#ok<AGROW>
        end
    end
end