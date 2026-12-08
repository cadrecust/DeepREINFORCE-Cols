function [colForces,wallForces,colData,wallData]=ExtractDesignForcesMSBuildingSAP2000...
    (ProgramPath, APIDLL_Path, Model_Path, Name_combo, Names_columns,...
     Names_walls, H_stories, modelOpen, minXsepWalls, minYsepWalls,...
     minXsepColumns, minYsepColumns)
%
% Inputs:
%   ProgramPath   - Full path to SAP2000.exe
%   APIDLL_Path   - Full path to SAP2000v1.dll
%   Model_Path    - Full path to the .sdb model file
%   Name_combo    - Cell array of load combination names (e.g., {'Combo1'})
%   Names_columns - Cell array of column section/property names (e.g., {'COL40X40'})
%   Names_walls   - Cell array of wall section/property names (e.g., {'WALLS300'})
%   modelOpen     - Logical. If true, attaches to an already running SAP2000
%                   instance with the model open. If false, starts a new
%                   SAP2000 instance and opens the model from disk.
%
% Outputs:
%   col_forces  - Struct with fields: Axial, M2, M3, V2, V3
%                 Each is [n_elements x 3] = [max_abs_value, element_ID, frame_name]
%   wall_forces - Struct with fields: F11, F22, M11, M22
%                 Each is [n_elements x 3] = [max_abs_value, element_ID, shell_name]
%
%--------------------------------------------------------------------
%    Notes:
%           To download the SM Toolbox visit:
%           https://github.com/RJ-Soft/SM-Toolbox/releases/tag/7.0.2
%--------------------------------------------------------------------
% LAST MODIFIED: L.F.Verduzco    2023-05-01
% Copyright (c)  School of Engineering.
%                HKUST
%--------------------------------------------------------------------
    n_stories = length(H_stories); % per-story heights
    Z_stories = cumsum(H_stories);
    
    %% Initialize output structures
    colForces  = struct( ...
        'Axial', [], 'M2', [], 'M3', [], 'V2', [], 'V3', [], ...
        'Units', struct(), ...
        'Geometry', {{}});

    wallForces = struct( ...
        'F11', [], 'F22', [], 'M11', [], 'M22', [], ...
        'Units', struct(), ...
        'Geometry', {{}});

    % ... (default modelOpen logic unchanged)

    %% Determine application type and version
    SM.App('sap');
    SM.Ver('22');
    
    %% ---------------- INITIALIZE SAP2000 INSTANCE ----------------
    if modelOpen
        % ================= ATTACH TO RUNNING INSTANCE =================
        fprintf('Attaching to running SAP2000 instance...\n');

        % Attach to the running SAP2000 application via COM
        try
            Sobj = actxGetRunningServer('CSI.SAP2000.API.SapObject');
        catch ME
            error(['Could not attach to a running SAP2000 instance. ', ...
                   'Make sure SAP2000 is open with the model loaded. ', ...
                   'Original error: %s'], ME.message);
        end

        % Bind the SapModel object from the running instance
        [Smdl] = SM.SapModel();

        % Verify that a model is actually open
        currentModel = SM.GetModelFilename();
        if isempty(currentModel) || strcmp(currentModel, '')
            error(['SAP2000 is running but no model appears to be open. ', ...
                   'Please open the model before calling this function ', ...
                   'with modelOpen = true.']);
        end

        fprintf('  Attached to model: %s\n', currentModel);
        fprintf('  (Skipping OpenFile since model is already open)\n');

    else
        % ================= START NEW INSTANCE AND OPEN FILE =================
        fprintf('Starting new SAP2000 instance...\n');

        % Create SAP2000 object
        [Sobj] = SM.Helper.CreateObject(ProgramPath, APIDLL_Path);

        % Create SapModel object
        [Smdl] = SM.SapModel();

        % Start SAP2000 application
        SM.ApplicationStart;

        % Open the model
        ret = SM.File.OpenFile(Model_Path);
        if ret ~= 0
            error('Failed to open model file: %s', Model_Path);
        end

        fprintf('  Model opened: %s\n', Model_Path);
    end
    
    %% Ensure analysis model exists
    ret = SM.Analyze.CreateAnalysisModel();

    %% ============ GET MODEL UNITS ============
    [colForceU, colMomentU, wallForceU, wallMomentU, wallStressU] = getModelUnitStrings();

    % Store units in the output structs, with a semantic name per field
    colForces.Units.Axial = colForceU;
    colForces.Units.V2    = colForceU;
    colForces.Units.V3    = colForceU;
    colForces.Units.M2    = colMomentU;
    colForces.Units.M3    = colMomentU;

    wallForces.Units.F11 = wallForceU;
    wallForces.Units.F22 = wallForceU;
    wallForces.Units.M11 = wallMomentU;
    wallForces.Units.M22 = wallMomentU;
    %% Get all frame object names
    [ret, NumberFrames, FrameNames] = SM.FrameObj.GetNameList();

    %% Get all area object names
    [ret, NumberAreas, AreaNames] = SM.AreaObj.GetNameList();
    
        %% ==================== EXTRACT COLUMN FORCES (GROUPED BY STORY, X, Y) ====================
    % Grouping key for each column object:
    %   { story_idx, round(x/minXsepColumns), round(y/minYsepColumns) }
    %
    % The story is determined from the column's mid-height (Centroid(3)).
    % All columns in the same story with the same snapped (x, y) position
    % are treated as one "column group". For each group we take the max
    % absolute value of Axial, M2, M3, V2, V3 across all columns in the group.
    %
    % After all stories are processed, we assign x_idx and y_idx ranks
    % WITHIN each story, from most negative to most positive.

    colData          = [];     % one row per column group
                               % columns: [maxAxial, maxM2, maxM3, maxV2, maxV3,
                               %           story_idx, x_idx, y_idx]
    col_names        = {};     % per group: name of the representative frame object
    colGeomData      = {};     % per group: geometry struct of the representative frame
    colGroupKey      = {};     % per group: {story_idx, x_round, y_round}

    fprintf('Processing columns grouped by story + XY position...\n');
    
    z_bottom = 0;
    for i_story = 1:n_stories
        z_top = Z_stories(i_story);

        fprintf('  Story %d: (%.2f, %.2f] ...\n', i_story, z_bottom, z_top);

        % Map from group key string -> group index within this story
        group_map    = containers.Map('KeyType','char','ValueType','any');
        story_groups = struct( ...
            'key',    {}, ...    % {x_round, y_round}
            'refXY',  {}, ...    % [x, y] reference centroid of the group
            'maxAxial', {}, 'nameAxial', {}, ...
            'maxM2',    {}, 'nameM2',    {}, ...
            'maxM3',    {}, 'nameM3',    {}, ...
            'maxV2',    {}, 'nameV2',    {}, ...
            'maxV3',    {}, 'nameV3',    {});

        for i = 1:NumberFrames
            frame_name = FrameNames{i};

            [ret, PropName, ~] = SM.FrameObj.GetSection(frame_name);
            if ret ~= 0 || ~ismember(PropName, Names_columns)
                continue;
            end

            % ---- 1. Geometry -> centroid ----
            col_geom = getColumnGeometry(frame_name);
            if isempty(col_geom.Centroid)
                continue;
            end
            z_c = col_geom.Centroid(3);

            % Story band filter
            if z_c <= z_bottom || z_c > z_top
                continue;
            end

            % ---- 2. Quantize the in-plan location ----
            x_r = round(col_geom.Centroid(1) / minXsepColumns);
            y_r = round(col_geom.Centroid(2) / minYsepColumns);

            key_str  = sprintf('%d|%d', x_r, y_r);
            key_data = {x_r, y_r};

            % ---- 3. Create group if new ----
            if ~isKey(group_map, key_str)
                group_map(key_str) = numel(story_groups) + 1;
                story_groups(end+1) = struct( ...
                    'key',      {key_data}, ...
                    'refXY',    [col_geom.Centroid(1), col_geom.Centroid(2)], ...
                    'maxAxial', 0, 'nameAxial', '', ...
                    'maxM2',    0, 'nameM2',    '', ...
                    'maxM3',    0, 'nameM3',    '', ...
                    'maxV2',    0, 'nameV2',    '', ...
                    'maxV3',    0, 'nameV3',    '');   %#ok<AGROW>
            end
            gi = group_map(key_str);

            % ---- 4. Extract forces for this column and update group maxima ----
            for c = 1:length(Name_combo)
                combo = Name_combo{c};

                [ret, NumberResults, Obj, ObjSta, Elm, ElmSta, LoadCase, ...
                 StepType, StepNum, P, V2, V3, T, M2, M3] = ...
                    SM.Results.FrameForce(frame_name, SM.eItemTypeElm.ObjectElm);

                if ret ~= 0 || NumberResults == 0
                    continue;
                end
                if ischar(LoadCase)
                    LoadCase = {LoadCase};
                end

                for r = 1:NumberResults
                    if ~strcmp(LoadCase{r}, combo)
                        continue;
                    end

                    v = abs(P(r));
                    if v > story_groups(gi).maxAxial
                        story_groups(gi).maxAxial  = v;
                        story_groups(gi).nameAxial = frame_name;
                    end

                    v = abs(M2(r));
                    if v > story_groups(gi).maxM2
                        story_groups(gi).maxM2  = v;
                        story_groups(gi).nameM2 = frame_name;
                    end

                    v = abs(M3(r));
                    if v > story_groups(gi).maxM3
                        story_groups(gi).maxM3  = v;
                        story_groups(gi).nameM3 = frame_name;
                    end

                    v = abs(V2(r));
                    if v > story_groups(gi).maxV2
                        story_groups(gi).maxV2  = v;
                        story_groups(gi).nameV2 = frame_name;
                    end

                    v = abs(V3(r));
                    if v > story_groups(gi).maxV3
                        story_groups(gi).maxV3  = v;
                        story_groups(gi).nameV3 = frame_name;
                    end
                end
            end
        end

        % ---- 5. Append this story's groups to the global outputs ----
        for gi = 1:numel(story_groups)
            g = story_groups(gi);

            colData = [colData; ...
                g.maxAxial, g.maxM2, g.maxM3, g.maxV2, g.maxV3, ...
                i_story, 0, 0];   %#ok<AGROW>  % x_idx, y_idx filled later

            col_names{end+1} = ...
                {g.nameAxial, g.nameM2, g.nameM3, g.nameV2, g.nameV3};   %#ok<AGROW>

            colGroupKey{end+1} = ...
                {i_story, g.key{1}, g.key{2}, g.refXY(1), g.refXY(2)};   %#ok<AGROW>

            % Representative geometry (use the frame that gave the max axial)
            colGeomData{end+1} = getColumnGeometry(g.nameAxial);          %#ok<AGROW>
        end

        z_bottom = z_top;
    end
    %% ==================== ASSIGN COLUMN POSITION INDICES (x_idx, y_idx) ====================
    % For each story independently, rank the column groups by their X
    % centroid and by their Y centroid. Ranks are 1-based, from most
    % negative to most positive. Columns in different stories are ranked
    % independently, because column layouts can change from story to story.

    if ~isempty(colData)

        for i_story = 1:n_stories
            
            % --- Collect this story's group indices ---
            story_row_idx = find(colData(:, 6) == i_story);
            if isempty(story_row_idx)
                continue;
            end

            x_cents = zeros(numel(story_row_idx), 1);
            y_cents = zeros(numel(story_row_idx), 1);
            for j = 1:numel(story_row_idx)
                k = story_row_idx(j);
                x_cents(j) = colGroupKey{k}{4};
                y_cents(j) = colGroupKey{k}{5};
            end

            % --- Snap to grid for exact comparison ---
            x_snap = round(x_cents / minXsepColumns) * minXsepColumns;
            y_snap = round(y_cents / minYsepColumns) * minYsepColumns;

            % --- Sorted unique positions for this story ---
            ux = sort(unique(x_snap), 'ascend');
            uy = sort(unique(y_snap), 'ascend');

            % --- Assign ranks ---
            for j = 1:numel(story_row_idx)
                k = story_row_idx(j);

                xi = find(abs(ux - x_snap(j)) < 1e-6, 1, 'first');
                yi = find(abs(uy - y_snap(j)) < 1e-6, 1, 'first');

                if isempty(xi), xi = NaN; end
                if isempty(yi), yi = NaN; end

                colData(k, 7) = xi;
                colData(k, 8) = yi;
            end
            fprintf('  Column story %d: %d distinct X, %d distinct Y\n', ...
                    i_story, numel(ux), numel(uy));
        end
    end
    %% ==================== EXTRACT WALL FORCES (GROUPED BY STORY, PLANE, X, Y) ====================
    % Grouping key for each shell element:
    %   { story_idx, NormalTo('X'|'Y'), round(x/X_tol), round(y/Y_tol) }
    %
    % NormalTo = 'X'  -> wall lies in the YZ plane (its normal points along X)
    % NormalTo = 'Y'  -> wall lies in the XZ plane (its normal points along Y)
    % NormalTo = 'Z'  -> slab; excluded from wall extraction
    %
    % For each resulting wall group we take the max absolute value of
    % F11, F22, M11, M22 across all shell elements in the group.
    %
    % Output per wall group (9 columns):
    %   [maxF11, idxF11, maxF22, idxF22,
    %    maxM11, idxM11, maxM22, idxM22, group_id]

    wallData        = [];      % numeric matrix, one row per wall group
    wall_data_names = {};      % per group: {nameF11, nameF22, nameM11, nameM22}
    wallGeomData    = {};      % per group: {geomF11, geomF22, geomM11, geomM22}
    wallGroupKey    = {};      % per group: {story_idx, NormalTo, x_round, y_round}

    fprintf('Processing walls: story + plane + XY grouping...\n');

    z_bottom = 0;
    for i_story = 1:n_stories
        z_top = Z_stories(i_story);

        fprintf('  Story %d: (%.2f, %.2f] ...\n', i_story, z_bottom, z_top);

        % ---- Build the set of wall groups for this story ----
        % Map from group key string -> group index (within this story)
        % and a running record of the max forces.
        group_map   = containers.Map('KeyType','char','ValueType','any');
        story_groups = struct( ...
            'key',   {}, ...      % {NormalTo, x_round, y_round}
            'refXY', {}, ...  % [x, y] reference centroid of the group
            'maxF11', {}, 'idxF11', {}, 'nameF11', {}, ...
            'maxF22', {}, 'idxF22', {}, 'nameF22', {}, ...
            'maxM11', {}, 'idxM11', {}, 'nameM11', {}, ...
            'maxM22', {}, 'idxM22', {}, 'nameM22', {});

        for i = 1:NumberAreas
            area_name = AreaNames{i};

            [ret, PropName] = SM.AreaObj.GetProperty(area_name);
            if ret ~= 0 || ~ismember(PropName, Names_walls)
                continue;
            end

            [ret, nelm, Elm] = SM.AreaObj.GetElm(area_name);
            if ret ~= 0 || nelm == 0
                continue;
            end

            for e = 1:nelm
                elm_name = Elm{e};

                % ---- 1. Geometry -> centroid + plane orientation ----
                elm_geom = getShellGeometry(elm_name);
                if isempty(elm_geom.Centroid)
                    continue;
                end
                z_c = elm_geom.Centroid(3);

                % Story band filter
                if z_c <= z_bottom || z_c > z_top
                    continue;
                end

                % ---- 2. Determine wall plane (exclude slabs) ----
                normal_axis = elm_geom.NormalTo;    % 'X', 'Y' or 'Z'
                if ~ismember(normal_axis, {'X','Y'})
                    % Slab or unknown orientation; skip
                    continue;
                end

                % ---- 3. Quantize BOTH centroid coordinates ----
                x_r = round(elm_geom.Centroid(1) / minXsepWalls);
                y_r = round(elm_geom.Centroid(2) / minYsepWalls);

                % The perpendicular coordinate is the one that matters for
                % identifying the *wall*; the parallel coordinate is recorded
                % only for the position ranking.
                if strcmp(normal_axis, 'X')
                    % Wall parallel to YZ.  Its perpendicular coordinate is X.
                    key_str  = sprintf('X|%d', x_r);
                else
                    % Wall parallel to XZ.  Its perpendicular coordinate is Y.
                    key_str  = sprintf('Y|%d', y_r);
                end
                key_data = {normal_axis, x_r, y_r};
                
                % ---- 4. Group key as a string ----
                
                if ~isKey(group_map, key_str)
                    group_map(key_str) = numel(story_groups) + 1;
                    story_groups(end+1) = struct( ...
                        'key',   {key_data}, ...   % {NormalTo, pos_round}
                        'refXY', [elm_geom.Centroid(1), elm_geom.Centroid(2)], ...
                        'maxF11', 0, 'idxF11', 0, 'nameF11', '', ...
                        'maxF22', 0, 'idxF22', 0, 'nameF22', '', ...
                        'maxM11', 0, 'idxM11', 0, 'nameM11', '', ...
                        'maxM22', 0, 'idxM22', 0, 'nameM22', '');   %#ok<AGROW>
                end
                
                gi = group_map(key_str);
                % ---- 5. Extract forces and update this group's maxima ----
                for c = 1:length(Name_combo)
                    combo = Name_combo{c};

                    [ret, NumberResults, ObjName, ElmName, PointElm, ...
                     LoadCase, StepType, StepNum, F11, F22, ...
                     F12, M11, M22, M12, V13, V23] = ...
                        SM.Results.AreaForceShell(elm_name, SM.eItemTypeElm.Element);

                    if ret ~= 0 || NumberResults == 0
                        continue;
                    end
                    if ischar(LoadCase)
                        LoadCase = {LoadCase};
                    end

                    for r = 1:NumberResults
                        if ~strcmp(LoadCase{r}, combo)
                            continue;
                        end

                        v = abs(F11(r));
                        if v > story_groups(gi).maxF11
                            story_groups(gi).maxF11  = v;
                            story_groups(gi).idxF11  = e;
                            story_groups(gi).nameF11 = elm_name;
                        end

                        v = abs(F22(r));
                        if v > story_groups(gi).maxF22
                            story_groups(gi).maxF22  = v;
                            story_groups(gi).idxF22  = e;
                            story_groups(gi).nameF22 = elm_name;
                        end

                        v = abs(M11(r));
                        if v > story_groups(gi).maxM11
                            story_groups(gi).maxM11  = v;
                            story_groups(gi).idxM11  = e;
                            story_groups(gi).nameM11 = elm_name;
                        end

                        v = abs(M22(r));
                        if v > story_groups(gi).maxM22
                            story_groups(gi).maxM22  = v;
                            story_groups(gi).idxM22  = e;
                            story_groups(gi).nameM22 = elm_name;
                        end
                    end
                end
            end
        end
        
        % ---- 6. Append this story's groups to the global outputs ----
        for gi = 1:numel(story_groups)
            g = story_groups(gi);

            wallData = [wallData; ...
                g.maxF11,  g.maxF22, g.maxM11, g.maxM22, i_story, 0, 0];   %#ok<AGROW>

            wall_data_names{end+1} = ...
                {g.nameF11, g.nameF22, g.nameM11, g.nameM22};   %#ok<AGROW>

            wallGroupKey{end+1} = ...
                {i_story, g.key{1}, g.key{2}, g.key{3}, ...
                 g.refXY(1), g.refXY(2)};   %#ok<AGROW>
             
            crit_names = {g.nameF11, g.nameF22, g.nameM11, g.nameM22};
            geom_k = cell(1, 4);
            for j = 1:4
                if isempty(crit_names{j})
                    geom_k{j} = struct();
                else
                    geom_k{j} = getShellGeometry(crit_names{j});
                end
            end
            wallGeomData{end+1} = geom_k;                        %#ok<AGROW>
        end

        z_bottom = z_top;
    end
    
    %% ==================== ASSIGN POSITION INDICES (x_idx, y_idx) ====================
    % For each orientation family (YZ-parallel, XZ-parallel), rank the groups
    % by their X centroid and by their Y centroid, independently. Ranks are
    % 1-based, from most negative to most positive.

    if ~isempty(wallData)

        % --- Collect the centroids per orientation family ---
        XY_by_normal = struct('X', [], 'Y', []);   % rows: [x_c, y_c]

        for k = 1:numel(wallGroupKey)
            nrm    = wallGroupKey{k}{2};
            x_cent = wallGroupKey{k}{5};
            y_cent = wallGroupKey{k}{6};
            XY_by_normal.(nrm)(end+1, :) = [x_cent, y_cent];   %#ok<AGROW>
        end

        % --- Build sorted unique position lists per family ---
        % Snapped to the same grid used for grouping, so equality is exact.
        uniqueX = struct('X', [], 'Y', []);
        uniqueY = struct('X', [], 'Y', []);

        families = {'X', 'Y'};
        for f = 1:2
            fam = families{f};
            XY  = XY_by_normal.(fam);
            if isempty(XY), continue; end

            x_snap = round(XY(:,1) / minXsepWalls) * minXsepWalls;
            y_snap = round(XY(:,2) / minYsepWalls) * minYsepWalls;

            uniqueX.(fam) = sort(unique(x_snap), 'ascend');
            uniqueY.(fam) = sort(unique(y_snap), 'ascend');
        end

        % --- Fill x_idx and y_idx in wallData ---
        % wallData columns: 1=maxF11, 2=maxF22, 3=maxM11, 4=maxM22,
        %                   5=story_idx, 6=x_idx, 7=y_idx
        for k = 1:numel(wallGroupKey)
            nrm    = wallGroupKey{k}{2};
            x_cent = wallGroupKey{k}{5};
            y_cent = wallGroupKey{k}{6};

            % Snap to the grid used for ranking
            x_snap = round(x_cent / minXsepWalls) * minXsepWalls;
            y_snap = round(y_cent / minYsepWalls) * minYsepWalls;

            % Find the rank of this snapped value in the family's sorted list
            x_idx = find(abs(uniqueX.(nrm) - x_snap) < 1e-6, 1, 'first');
            y_idx = find(abs(uniqueY.(nrm) - y_snap) < 1e-6, 1, 'first');

            if isempty(x_idx)
                warning('No X rank found for wall group %d (nrm=%s, x_snap=%.3f).', ...
                        k, nrm, x_snap);
                x_idx = NaN;
            end
            if isempty(y_idx)
                warning('No Y rank found for wall group %d (nrm=%s, y_snap=%.3f).', ...
                        k, nrm, y_snap);
                y_idx = NaN;
            end

            wallData(k, 6) = x_idx;
            wallData(k, 7) = y_idx;
        end

        % --- Optional diagnostic ---
        fprintf('Assigned position indices:\n');
        fprintf('  YZ-parallel walls: %d distinct X, %d distinct Y\n', ...
                numel(uniqueX.X), numel(uniqueY.X));
        fprintf('  XZ-parallel walls: %d distinct X, %d distinct Y\n', ...
                numel(uniqueX.Y), numel(uniqueY.Y));
    end
    
    %% ==================== FORMAT OUTPUTS ====================
        %% Column forces: each field is [n_groups x 5] =
    %   [max_abs_value, story_idx, x_idx, y_idx, frame_name_num]
    if ~isempty(colData)
        n_groups = size(colData, 1);

        colForces.Axial = zeros(n_groups, 5);
        colForces.M2    = zeros(n_groups, 5);
        colForces.M3    = zeros(n_groups, 5);
        colForces.V2    = zeros(n_groups, 5);
        colForces.V3    = zeros(n_groups, 5);

        for k = 1:n_groups
            story_idx = colData(k, 6);
            x_idx     = colData(k, 7);
            y_idx     = colData(k, 8);
            names_k   = col_names{k};

            frame_num = names_k{1};
            colForces.Axial(k, :) = [colData(k, 1), story_idx, x_idx, y_idx, frame_num];

            frame_num = (names_k{2});
            colForces.M2(k, :)    = [colData(k, 2), story_idx, x_idx, y_idx, frame_num];

            frame_num = (names_k{3});
            colForces.M3(k, :)    = [colData(k, 3), story_idx, x_idx, y_idx, frame_num];

            frame_num = (names_k{4});
            colForces.V2(k, :)    = [colData(k, 4), story_idx, x_idx, y_idx, frame_num];

            frame_num = (names_k{5});
            colForces.V3(k, :)    = [colData(k, 5), story_idx, x_idx, y_idx, frame_num];
        end

    end
    
    %% Wall forces: each field is [n_groups x 4] =
    %   [max_abs_value, shell_element_index, shell_element_name_num, story_idx]
    if ~isempty(wallData)
        n_groups = size(wallData, 1);

        wallForces.F11 = zeros(n_groups, 5);
        wallForces.F22 = zeros(n_groups, 5);
        wallForces.M11 = zeros(n_groups, 5);
        wallForces.M22 = zeros(n_groups, 5);

        for k = 1:n_groups
            story_idx = wallData(k, 5);
            x_idx = wallData(k, 6);
            y_idx = wallData(k, 7);
            names_k   = wall_data_names{k};

            shell_name_num = (names_k{1});
            wallForces.F11(k, :) = [wallData(k, 1), ...
                                    shell_name_num, story_idx, x_idx, y_idx];

            shell_name_num = (names_k{2});
            wallForces.F22(k, :) = [wallData(k, 2), ...
                                    shell_name_num, story_idx, x_idx, y_idx];
            
            shell_name_num = (names_k{3});
            wallForces.M11(k, :) = [wallData(k, 3), ...
                                    shell_name_num, story_idx, x_idx, y_idx];

            shell_name_num = (names_k{4});
            wallForces.M22(k, :) = [wallData(k, 4), ...
                                    shell_name_num, story_idx, x_idx, y_idx];
        end

        wallForces.ShellNames = wall_data_names;

        % NEW: expose the group key for each row
        % Each entry is {story_idx, NormalTo, x_rounded, y_rounded}
        % where NormalTo = 'X' means wall parallel to YZ plane,
        %       NormalTo = 'Y' means wall parallel to XZ plane.
        wallForces.GroupKey = wallGroupKey;
    end
    
    %% ==================== CLEANUP ====================
    % Only exit SAP2000 if WE started it. If the user had it open,
    % leave it open so they don't lose their work / session.
    if ~modelOpen
        SM.ApplicationExit(false);
        fprintf('  SAP2000 instance closed.\n');
    else
        fprintf('  Leaving SAP2000 running (model was already open).\n');
    end

    fprintf('Extraction complete.\n');
    fprintf('  Columns processed: %d\n', size(colData, 1));
    fprintf('  Walls processed: %d\n',   size(wallData, 1));
end
% ------------------------------ End -----------------------------------
function [colForceU, colMomentU, wallForceU, wallMomentU, wallStressU] = ...
    getModelUnitStrings()
% GETMODELUNITSTRINGS Returns unit strings based on the model's present units
%
% Returns:
%   colForceU    - Force unit for frame P, V2, V3       (e.g., 'kN')
%   colMomentU   - Moment unit for frame M2, M3, T      (e.g., 'kN-m')
%   wallForceU   - Membrane force per length for shell  (e.g., 'kN/m')
%   wallMomentU  - Bending moment per length for shell  (e.g., 'kN-m/m')
%   wallStressU  - Stress unit for shell                (e.g., 'kPa')

    %unitsEnum = SM.GetPresentUnits();   % <-- present units (matches GUI)
    unitsEnum = SM.GetDatabaseUnits();   % <-- database units (matches API raw values)
    switch unitsEnum
        case SM.eUnits.lb_in_F
            colForceU   = 'lb';        colMomentU  = 'lb-in';
            wallForceU  = 'lb/in';     wallMomentU = 'lb-in/in';
            wallStressU = 'psi';
        case SM.eUnits.lb_ft_F
            colForceU   = 'lb';        colMomentU  = 'lb-ft';
            wallForceU  = 'lb/ft';     wallMomentU = 'lb-ft/ft';
            wallStressU = 'psf';
        case SM.eUnits.kip_in_F
            colForceU   = 'kip';       colMomentU  = 'kip-in';
            wallForceU  = 'kip/in';    wallMomentU = 'kip-in/in';
            wallStressU = 'ksi';
        case SM.eUnits.kip_ft_F
            colForceU   = 'kip';       colMomentU  = 'kip-ft';
            wallForceU  = 'kip/ft';    wallMomentU = 'kip-ft/ft';
            wallStressU = 'ksf';
        case SM.eUnits.kN_mm_C
            colForceU   = 'kN';        colMomentU  = 'kN-mm';
            wallForceU  = 'kN/mm';     wallMomentU = 'kN-mm/mm';
            wallStressU = 'MPa';
        case SM.eUnits.kN_m_C
            colForceU   = 'kN';        colMomentU  = 'kN-m';
            wallForceU  = 'kN/m';      wallMomentU = 'kN-m/m';
            wallStressU = 'kPa';
        case SM.eUnits.kN_cm_C
            colForceU   = 'kN';        colMomentU  = 'kN-cm';
            wallForceU  = 'kN/cm';     wallMomentU = 'kN-cm/cm';
            wallStressU = 'kPa';
        case SM.eUnits.kgf_mm_C
            colForceU   = 'kgf';       colMomentU  = 'kgf-mm';
            wallForceU  = 'kgf/mm';    wallMomentU = 'kgf-mm/mm';
            wallStressU = 'kgf/mm^2';
        case SM.eUnits.kgf_m_C
            colForceU   = 'kgf';       colMomentU  = 'kgf-m';
            wallForceU  = 'kgf/m';     wallMomentU = 'kgf-m/m';
            wallStressU = 'kgf/m^2';
        case SM.eUnits.kgf_cm_C
            colForceU   = 'kgf';       colMomentU  = 'kgf-cm';
            wallForceU  = 'kgf/cm';    wallMomentU = 'kgf-cm/cm';
            wallStressU = 'kgf/cm^2';
        case SM.eUnits.N_mm_C
            colForceU   = 'N';         colMomentU  = 'N-mm';
            wallForceU  = 'N/mm';      wallMomentU = 'N-mm/mm';
            wallStressU = 'MPa';
        case SM.eUnits.N_m_C
            colForceU   = 'N';         colMomentU  = 'N-m';
            wallForceU  = 'N/m';       wallMomentU = 'N-m/m';
            wallStressU = 'Pa';
        case SM.eUnits.N_cm_C
            colForceU   = 'N';         colMomentU  = 'N-cm';
            wallForceU  = 'N/cm';      wallMomentU = 'N-cm/cm';
            wallStressU = 'Pa';
        case SM.eUnits.Ton_mm_C
            colForceU   = 'tonf';      colMomentU  = 'tonf-mm';
            wallForceU  = 'tonf/mm';   wallMomentU = 'tonf-mm/mm';
            wallStressU = 'tonf/mm^2';
        case SM.eUnits.Ton_m_C
            colForceU   = 'tonf';      colMomentU  = 'tonf-m';
            wallForceU  = 'tonf/m';    wallMomentU = 'tonf-m/m';
            wallStressU = 'tonf/m^2';
        case SM.eUnits.Ton_cm_C
            colForceU   = 'tonf';      colMomentU  = 'tonf-cm';
            wallForceU  = 'tonf/cm';   wallMomentU = 'tonf-cm/cm';
            wallStressU = 'tonf/cm^2';
        otherwise
            colForceU = '?';  colMomentU = '?';
            wallForceU = '?'; wallMomentU = '?'; wallStressU = '?';
            warning('Unknown unit system enum: %d', unitsEnum);
    end
end

function geom = getShellGeometry(elm_name)
% GETSHELLGEOMETRY Retrieves geometry and orientation of a shell element.
%
% Returns a struct with fields:
%   .Name          - shell element name
%   .Points        - cell array of 4 point element names (corners)
%   .Coords        - [4 x 3] matrix of corner coordinates (global XYZ)
%   .Centroid      - [1 x 3] centroid of the 4 corners
%   .LocalAxes     - [3 x 3] direction cosine matrix (columns = local 1,2,3)
%   .ParallelTo    - string: 'X', 'Y', or 'Z' (closest global axis to local-1)
%   .NormalTo      - string: 'X', 'Y', or 'Z' (closest global axis to local-3)
%   .IsVertical    - true if normal is horizontal (wall is vertical)
%   .IsHorizontal  - true if normal is vertical (wall is horizontal)

    geom = struct('Name', elm_name, 'Points', {{}}, 'Coords', [], ...
                  'Centroid', [], 'LocalAxes', [], ...
                  'ParallelTo', '', 'NormalTo', '', ...
                  'IsVertical', false, 'IsHorizontal', false);

    % ---- 1. Corner points ----
    [ret, NumberPoints, PointNames] = SM.AreaElm.GetPoints(elm_name);
    if ret ~= 0 || NumberPoints < 3
        return;
    end

    if ischar(PointNames)
        PointNames = {PointNames};
    end
    geom.Points = PointNames;

    % ---- 2. Corner coordinates ----
    N = numel(PointNames);
    Coords = zeros(N, 3);
    for p = 1:N
        [ret, xp, yp, zp] = SM.PointElm.GetCoordCartesian(PointNames{p});
        if ret == 0
            Coords(p, :) = [xp, yp, zp];
        end
    end
    geom.Coords   = Coords;
    geom.Centroid = mean(Coords, 1);

    % ---- 3. Local axes / transformation matrix ----
    [ret, Value] = SM.AreaElm.GetTransformationMatrix(elm_name);
    if ret ~= 0 || numel(Value) < 9
        return;
    end

    % Value = [c0 c1 c2; c3 c4 c5; c6 c7 c8]
    % Column 1 = local-1 axis direction cosines in global XYZ
    % Column 2 = local-2 axis
    % Column 3 = local-3 axis (element normal)
    T = reshape(Value, 3, 3);   % reshape column-major
    % Note: MATLAB reshape is column-major, so T(:,1) = (c0,c3,c6). Good.
    geom.LocalAxes = T;

    % ---- 4. Classify orientation ----
    % Which global axis is local-1 closest to?
    [~, i1] = max(abs(T(:,1)));
    globalAxes = {'X','Y','Z'};
    geom.ParallelTo = globalAxes{i1};

    % Which global axis is local-3 (normal) closest to?
    [~, i3] = max(abs(T(:,3)));
    geom.NormalTo = globalAxes{i3};

    geom.IsVertical   = (i3 ~= 3);   % normal is horizontal => wall is vertical
    geom.IsHorizontal = (i3 == 3);   % normal is vertical  => wall is horizontal
end
function geom = getColumnGeometry(frame_name)
% GETCOLUMNGEOMETRY Retrieves geometry of a frame (column) object.
%
% Returns a struct with fields:
%   .Name        - frame object name
%   .PointNames  - {1 x 2} cell array: I-end, J-end point names
%   .Coords      - [2 x 3] matrix: [I-end; J-end] coordinates (global XYZ)
%   .Centroid    - [1 x 3] midpoint of the two ends
%   .Length      - Euclidean length of the frame
%   .Direction   - [1 x 3] unit vector from I-end to J-end
%   .IsVertical  - true if direction is predominantly along global Z

    geom = struct('Name', frame_name, 'PointNames', {{}}, ...
                  'Coords', [], 'Centroid', [], 'Length', [], ...
                  'Direction', [], 'IsVertical', false);

    % ---- 1. End point names ----
    [ret, Point1, Point2] = SM.FrameObj.GetPoints(frame_name);
    if ret ~= 0
        return;
    end
    geom.PointNames = {Point1, Point2};
    
    % ---- 2. End point coordinates ----
    [ret1, x1, y1, z1] = SM.PointObj.GetCoordCartesian(Point1);
    [ret2, x2, y2, z2] = SM.PointObj.GetCoordCartesian(Point2);
    if ret1 ~= 0 || ret2 ~= 0
        return;
    end

    geom.Coords = [x1, y1, z1; x2, y2, z2];

    % ---- 3. Derived quantities ----
    v = geom.Coords(2,:) - geom.Coords(1,:);
    geom.Length    = norm(v);
    geom.Centroid  = mean(geom.Coords, 1);
    if geom.Length > 0
        geom.Direction = v / geom.Length;
        [~, imax] = max(abs(geom.Direction));
        geom.IsVertical = (imax == 3);   % mostly along global Z
    end
end