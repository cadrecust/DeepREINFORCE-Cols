function [colForces,wallForces,colData,wallData]=ExtractDesignForcesModelSAP2000_v2(...
    ProgramPath, APIDLL_Path, Model_Path, Name_combo, Names_columns,...
     Names_walls, H_stories, modelOpen, minXsepWalls, minYsepWalls)
%
% Inputs:
%   ProgramPath   - Full path to SAP2000.exe
%   APIDLL_Path   - Full path to SAP2000v1.dll
%   Model_Path    - Full path to the .sdb model file
%   Name_combo    - Cell array of load combination names (e.g., {'Combo1','Combo2'})
%   Names_columns - Cell array of column section/property names
%   Names_walls   - Cell array of wall section/property names
%   modelOpen     - Logical. Attach to running instance vs. start new.
%   minXsepWalls  - Wall-plane separation tolerance in X
%   minYsepWalls  - Wall-plane separation tolerance in Y
%
% Outputs:
%   colForces  - Struct with fields Axial,M2,M3,V2,V3. Each is
%                [nRows x 7]:
%                  1 = value
%                  2 = story index
%                  3 = x_idx
%                  4 = y_idx
%                  5 = frame number (SAP element)
%                  6 = pos (1=bottom, 2=top for Axial/M2/M3; 0 for V2/V3)
%                  7 = combo index (1..nCombos)
%   wallForces - Struct with fields F11,F22,M11,M22. Same row layout.
%   colData    - Internal matrix, one row per (col, story, field, pos, combo):
%                  [value, story_idx, x_idx, y_idx, pos, combo_idx]
%   wallData   - Internal matrix, one row per (wall, story):
%                  [maxF11,maxF22,maxM11,maxM22,story_idx,x_idx,y_idx]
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

    TOL_XY = 1e-6;   % [m] exact-match tolerance for column (X,Y)

    % Make all string-list inputs cell-safe
    if ischar(Name_combo),    Name_combo    = {Name_combo};    end
    if ischar(Names_columns), Names_columns = {Names_columns}; end
    if ischar(Names_walls),   Names_walls   = {Names_walls};   end

    n_stories = length(H_stories);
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

    %% Determine application type and version
    SM.App('sap');  SM.Ver('22');

    %% ---------------- INITIALIZE SAP2000 INSTANCE ----------------
    if modelOpen
        fprintf('Attaching to running SAP2000 instance...\n');
        try
            Sobj = actxGetRunningServer('CSI.SAP2000.API.SapObject');
        catch ME
            error(['Could not attach to a running SAP2000 instance. ', ...
                   'Make sure SAP2000 is open with the model loaded. ', ...
                   'Original error: %s'], ME.message);
        end
        [Smdl] = SM.SapModel();
        currentModel = SM.GetModelFilename();
        if isempty(currentModel) || strcmp(currentModel, '')
            error(['SAP2000 is running but no model appears to be open. ', ...
                   'Please open the model before calling this function ', ...
                   'with modelOpen = true.']);
        end
        fprintf('  Attached to model: %s\n', currentModel);
        fprintf('  (Skipping OpenFile since model is already open)\n');
    else
        fprintf('Starting new SAP2000 instance...\n');
        [Sobj] = SM.Helper.CreateObject(ProgramPath, APIDLL_Path);
        [Smdl] = SM.SapModel();
        SM.ApplicationStart;
        ret = SM.File.OpenFile(Model_Path);
        if ret ~= 0
            error('Failed to open model file: %s', Model_Path);
        end
        fprintf('  Model opened: %s\n', Model_Path);
    end

    ret = SM.Analyze.CreateAnalysisModel(); %#ok<NASGU>

    %% ============ GET MODEL UNITS ============
    [colForceU, colMomentU, wallForceU, wallMomentU, ~] = getModelUnitStrings();

    colForces.Units.Axial = colForceU;
    colForces.Units.V2    = colForceU;
    colForces.Units.V3    = colForceU;
    colForces.Units.M2    = colMomentU;
    colForces.Units.M3    = colMomentU;
    wallForces.Units.F11  = wallForceU;
    wallForces.Units.F22  = wallForceU;
    wallForces.Units.M11  = wallMomentU;
    wallForces.Units.M22  = wallMomentU;

    [~, NumberFrames, FrameNames] = SM.FrameObj.GetNameList();
    [~, NumberAreas,  AreaNames]  = SM.AreaObj.GetNameList();

    %% ==================== COLUMN EXTRACTION ====================
    % Per column, per story, per combo, we produce:
    %   Axial / M2 / M3 : 2 rows  -> [value, story, x_idx, y_idx, pos, combo]
    %                     pos = 1 (bottom) then 2 (top)
    %   V2 / V3         : 1 row   -> [max_abs, story, x_idx, y_idx, 0, combo]

    colData     = [];
    col_names   = {};
    colGeomData = {};
    colGroupKey = {};
    colFields   = {};

    nCombos = numel(Name_combo);
    fprintf('Processing columns grouped by story + exact XY (nCombos=%d) ...\n', nCombos);

    z_bottom = 0;
    for i_story = 1:n_stories
        z_top = Z_stories(i_story);
        fprintf('  Story %d: (%.4f, %.4f] ...\n', i_story, z_bottom, z_top);

        candidates = struct('name', {}, 'x', {}, 'y', {}, 'z', {});
        for i = 1:NumberFrames
            frame_name = FrameNames{i};
            [ret, PropName, ~] = SM.FrameObj.GetSection(frame_name);
            if ret ~= 0, continue; end
            if iscell(PropName)
                if isempty(PropName), continue; end
                PropName = PropName{1};
            end
            if ~any(strcmp(PropName, Names_columns)), continue; end
            g = getColumnGeometry(frame_name);
            if isempty(g.Centroid), continue; end
            z_c = g.Centroid(3);
            if z_c <= z_bottom || z_c > z_top, continue; end

            candidates(end+1).name = frame_name;   %#ok<AGROW>
            candidates(end).x      = g.Centroid(1);
            candidates(end).y      = g.Centroid(2);
            candidates(end).z      = z_c;
        end

        if isempty(candidates)
            z_bottom = z_top; continue;
        end

        % ---- group by exact (X,Y) within TOL_XY ----
        groups = struct('refX', {}, 'refY', {}, ...
                        'names', {}, 'zs', {}, 'geoms', {});
        for c = 1:numel(candidates)
            x = candidates(c).x;  y = candidates(c).y;
            gi = 0;
            for k = 1:numel(groups)
                if abs(groups(k).refX - x) <= TOL_XY && ...
                   abs(groups(k).refY - y) <= TOL_XY
                    gi = k; break;
                end
            end
            if gi == 0
                groups(end+1) = struct('refX', x, 'refY', y, ...
                    'names', {{}}, 'zs', [], 'geoms', {{}}); %#ok<AGROW>
                gi = numel(groups);
            end
            groups(gi).names{end+1} = candidates(c).name;
            groups(gi).zs(end+1)    = candidates(c).z;
            groups(gi).geoms{end+1} = getColumnGeometry(candidates(c).name);
        end

        % ---- per group: bottom frame (min z), top frame (max z) ----
        for gi = 1:numel(groups)
            [~, iBot] = min(groups(gi).zs);
            [~, iTop] = max(groups(gi).zs);
            botName = groups(gi).names{iBot};
            topName = groups(gi).names{iTop};
            gb = groups(gi).geoms{iBot};
            gt = groups(gi).geoms{iTop};

            for ic = 1:nCombos
                thisCombo = Name_combo(ic);

                [P_b,  M2_b,  M3_b,  V2_b,  V3_b] = frameForcesForCombo(botName, thisCombo);
                [P_t,  M2_t,  M3_t,  V2_t,  V3_t] = frameForcesForCombo(topName, thisCombo);

                P_bot  = P_b(1);   P_top  = P_t(2);
                M2_bot = M2_b(1);  M2_top = M2_t(2);
                M3_bot = M3_b(1);  M3_top = M3_t(2);

                V2max = max(abs(V2_b), abs(V2_t));
                V3max = max(abs(V3_b), abs(V3_t));

                if any(isnan([P_bot P_top M2_bot M2_top M3_bot M3_top V2max V3max]))
                    fprintf('  Skipping column (%.3f, %.3f) story %d combo %d: NaN forces.\n', ...
                        groups(gi).refX, groups(gi).refY, i_story, ic);
                    continue;
                end

                % push Axial (bot, top)
                colData     = [colData; P_bot,  i_story, 0, 0, 1, ic; ...
                                        P_top,  i_story, 0, 0, 2, ic];  %#ok<AGROW>
                col_names   = [col_names, {botName, topName}];           %#ok<AGROW>
                colGeomData = [colGeomData, {gb, gt}];                   %#ok<AGROW>
                colFields   = [colFields, {{'Axial','bot'}}, {{'Axial','top'}}]; %#ok<AGROW>

                % push M2 (bot, top)
                colData     = [colData; M2_bot, i_story, 0, 0, 1, ic; ...
                                        M2_top, i_story, 0, 0, 2, ic];  %#ok<AGROW>
                col_names   = [col_names, {botName, topName}];           %#ok<AGROW>
                colGeomData = [colGeomData, {gb, gt}];                   %#ok<AGROW>
                colFields   = [colFields, {{'M2','bot'}}, {{'M2','top'}}]; %#ok<AGROW>

                % push M3 (bot, top)
                colData     = [colData; M3_bot, i_story, 0, 0, 1, ic; ...
                                        M3_top, i_story, 0, 0, 2, ic];  %#ok<AGROW>
                col_names   = [col_names, {botName, topName}];           %#ok<AGROW>
                colGeomData = [colGeomData, {gb, gt}];                   %#ok<AGROW>
                colFields   = [colFields, {{'M3','bot'}}, {{'M3','top'}}]; %#ok<AGROW>

                % push V2 (max-abs, pos=0)
                colData     = [colData; V2max, i_story, 0, 0, 0, ic];    %#ok<AGROW>
                col_names   = [col_names, {botName}];                    %#ok<AGROW>
                colGeomData = [colGeomData, {gb}];                       %#ok<AGROW>
                colFields   = [colFields, {{'V2','max'}}];               %#ok<AGROW>

                % push V3 (max-abs, pos=0)
                colData     = [colData; V3max, i_story, 0, 0, 0, ic];    %#ok<AGROW>
                col_names   = [col_names, {botName}];                    %#ok<AGROW>
                colGeomData = [colGeomData, {gb}];                       %#ok<AGROW>
                colFields   = [colFields, {{'V3','max'}}];               %#ok<AGROW>

                % group key: one entry per pushed row (8 per combo)
                keyRow = {i_story, groups(gi).refX, groups(gi).refY, ...
                          groups(gi).refX, groups(gi).refY};
                colGroupKey = [colGroupKey, repmat({keyRow},1,8)];       %#ok<AGROW>
            end
        end

        z_bottom = z_top;
    end

    %% ============ ASSIGN X_IDX / Y_IDX (exact match, per story) ============
    if ~isempty(colData)
        for i_story = 1:n_stories
            rows = find(colData(:,2) == i_story);
            if isempty(rows), continue; end

            xs = cellfun(@(k) k{2}, colGroupKey(rows));
            ys = cellfun(@(k) k{3}, colGroupKey(rows));

            ux = unique(round(xs / TOL_XY) * TOL_XY);
            uy = unique(round(ys / TOL_XY) * TOL_XY);
            ux = sort(ux);  uy = sort(uy);

            for j = 1:numel(rows)
                k  = rows(j);
                xq = round(colGroupKey{k}{2} / TOL_XY) * TOL_XY;
                yq = round(colGroupKey{k}{3} / TOL_XY) * TOL_XY;
                xi = find(abs(ux - xq) <= TOL_XY, 1, 'first');
                yi = find(abs(uy - yq) <= TOL_XY, 1, 'first');
                if isempty(xi), xi = NaN; end
                if isempty(yi), yi = NaN; end
                colData(k,3) = xi;
                colData(k,4) = yi;
            end
            fprintf('  Column story %d: %d distinct X, %d distinct Y\n', ...
                    i_story, numel(ux), numel(uy));
        end
    end

    %% ==================== WALL EXTRACTION ====================
    wallData        = [];
    wall_data_names = {};
    wallGeomData    = {};
    wallGroupKey    = {};
    if isempty(Names_walls)
        fprintf('Skipping wall extraction (no wall section names provided).\n');
    else
        fprintf('Processing walls: story + plane + XY grouping...\n');
        z_bottom = 0;
        for i_story = 1:n_stories
            z_top = Z_stories(i_story);
            fprintf('  Story %d: (%.2f, %.2f] ...\n', i_story, z_bottom, z_top);

            group_map   = containers.Map('KeyType','char','ValueType','any');
            story_groups = struct( ...
                'key',   {}, ...
                'refXY', {}, ...
                'maxF11', {}, 'idxF11', {}, 'nameF11', {}, ...
                'maxF22', {}, 'idxF22', {}, 'nameF22', {}, ...
                'maxM11', {}, 'idxM11', {}, 'nameM11', {}, ...
                'maxM22', {}, 'idxM22', {}, 'nameM22', {});

            for i = 1:NumberAreas
                area_name = AreaNames{i};
                [ret, PropName] = SM.AreaObj.GetProperty(area_name);
                if ret ~= 0, continue; end
                if iscell(PropName)
                    if isempty(PropName), continue; end
                    PropName = PropName{1};
                end
                if ~any(strcmp(PropName, Names_walls)), continue; end

                [ret, nelm, Elm] = SM.AreaObj.GetElm(area_name);
                if ret ~= 0 || nelm == 0, continue; end
                if ischar(Elm), Elm = {Elm}; end

                for e = 1:nelm
                    elm_name = Elm{e};
                    elm_geom = getShellGeometry(elm_name);
                    if isempty(elm_geom.Centroid), continue; end
                    z_c = elm_geom.Centroid(3);
                    if z_c <= z_bottom || z_c > z_top, continue; end

                    normal_axis = elm_geom.NormalTo;
                    if ~ismember(normal_axis, {'X','Y'}), continue; end

                    x_r = round(elm_geom.Centroid(1) / minXsepWalls);
                    y_r = round(elm_geom.Centroid(2) / minYsepWalls);
                    if strcmp(normal_axis, 'X')
                        key_str = sprintf('X|%d', x_r);
                    else
                        key_str = sprintf('Y|%d', y_r);
                    end
                    key_data = {normal_axis, x_r, y_r};

                    if ~isKey(group_map, key_str)
                        group_map(key_str) = numel(story_groups) + 1;
                        story_groups(end+1) = struct( ...
                            'key',   {key_data}, ...
                            'refXY', [elm_geom.Centroid(1), elm_geom.Centroid(2)], ...
                            'maxF11', 0, 'idxF11', 0, 'nameF11', '', ...
                            'maxF22', 0, 'idxF22', 0, 'nameF22', '', ...
                            'maxM11', 0, 'idxM11', 0, 'nameM11', '', ...
                            'maxM22', 0, 'idxM22', 0, 'nameM22', '');   %#ok<AGROW>
                    end
                    gi = group_map(key_str);

                    for c = 1:nCombos
                        combo = Name_combo{c};
                        [ret, NumberResults, ~, ~, ~, LoadCase, ~, ~, ...
                         F11, F22, ~, M11, M22, ~, ~, ~] = ...
                            SM.Results.AreaForceShell(elm_name, SM.eItemTypeElm.Element);
                        if ret ~= 0 || NumberResults == 0, continue; end
                        if ischar(LoadCase), LoadCase = {LoadCase}; end

                        for r = 1:NumberResults
                            if ~strcmp(LoadCase{r}, combo), continue; end
                            v = abs(F11(r));
                            if v > story_groups(gi).maxF11
                                story_groups(gi).maxF11 = v; story_groups(gi).idxF11 = e;
                                story_groups(gi).nameF11 = elm_name;
                            end
                            v = abs(F22(r));
                            if v > story_groups(gi).maxF22
                                story_groups(gi).maxF22 = v; story_groups(gi).idxF22 = e;
                                story_groups(gi).nameF22 = elm_name;
                            end
                            v = abs(M11(r));
                            if v > story_groups(gi).maxM11
                                story_groups(gi).maxM11 = v; story_groups(gi).idxM11 = e;
                                story_groups(gi).nameM11 = elm_name;
                            end
                            v = abs(M22(r));
                            if v > story_groups(gi).maxM22
                                story_groups(gi).maxM22 = v; story_groups(gi).idxM22 = e;
                                story_groups(gi).nameM22 = elm_name;
                            end
                        end
                    end
                end
            end

            for gi = 1:numel(story_groups)
                g = story_groups(gi);
                wallData = [wallData; ...
                    g.maxF11, g.maxF22, g.maxM11, g.maxM22, i_story, 0, 0]; %#ok<AGROW>
                wall_data_names{end+1} = {g.nameF11, g.nameF22, g.nameM11, g.nameM22}; %#ok<AGROW>
                kk = g.key{1};
                wallGroupKey{end+1} = {i_story, kk{1}, kk{2}, kk{3}, ...
                                       g.refXY(1), g.refXY(2)}; %#ok<AGROW>
                crit_names = {g.nameF11, g.nameF22, g.nameM11, g.nameM22};
                geom_k = cell(1, 4);
                for j = 1:4
                    if isempty(crit_names{j})
                        geom_k{j} = struct();
                    else
                        geom_k{j} = getShellGeometry(crit_names{j});
                    end
                end
                wallGeomData{end+1} = geom_k; %#ok<AGROW>
            end
            z_bottom = z_top;
        end

        if ~isempty(wallData)
            XY_by_normal = struct('X', [], 'Y', []);
            for k = 1:numel(wallGroupKey)
                nrm    = wallGroupKey{k}{2};
                x_cent = wallGroupKey{k}{5};
                y_cent = wallGroupKey{k}{6};
                XY_by_normal.(nrm)(end+1, :) = [x_cent, y_cent]; %#ok<AGROW>
            end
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
            for k = 1:numel(wallGroupKey)
                nrm    = wallGroupKey{k}{2};
                x_cent = wallGroupKey{k}{5};
                y_cent = wallGroupKey{k}{6};
                x_snap = round(x_cent / minXsepWalls) * minXsepWalls;
                y_snap = round(y_cent / minYsepWalls) * minYsepWalls;
                x_idx = find(abs(uniqueX.(nrm) - x_snap) < 1e-6, 1, 'first');
                y_idx = find(abs(uniqueY.(nrm) - y_snap) < 1e-6, 1, 'first');
                if isempty(x_idx), x_idx = NaN; end
                if isempty(y_idx), y_idx = NaN; end
                wallData(k, 6) = x_idx;
                wallData(k, 7) = y_idx;
            end
            fprintf('Assigned position indices:\n');
            fprintf('  YZ-parallel walls: %d distinct X, %d distinct Y\n', ...
                    numel(uniqueX.X), numel(uniqueY.X));
            fprintf('  XZ-parallel walls: %d distinct X, %d distinct Y\n', ...
                    numel(uniqueX.Y), numel(uniqueY.Y));
        end
    end

    %% ==================== FORMAT OUTPUTS ====================
    % colForces fields are [nRows x 7]:
    %   [value, story_idx, x_idx, y_idx, frame_num, pos, combo_idx]
    %   pos = 1 (bottom) / 2 (top) for Axial, M2, M3
    %   pos = 0 (max-abs only)      for V2, V3
    if ~isempty(colData)
        fieldSpecs = { ...
            'Axial', {'bot','top'}; ...
            'M2',    {'bot','top'}; ...
            'M3',    {'bot','top'}; ...
            'V2',    {'max'}; ...
            'V3',    {'max'} };

        for f = 1:size(fieldSpecs,1)
            fn = fieldSpecs{f,1};
            sel = find(cellfun(@(c) strcmp(c{1},fn), colFields));
            M = zeros(numel(sel), 7);
            for j = 1:numel(sel)
                k = sel(j);
                M(j,:) = [colData(k,1), colData(k,2), colData(k,3), ...
                          colData(k,4), str2double(col_names{k}), ...
                          colData(k,5), colData(k,6)];
            end
            colForces.(fn) = M;
        end
        colForces.Geometry = colGeomData;
        colForces.GroupKey = colGroupKey;
    end

    %% ==================== CLEANUP ====================
    if ~modelOpen
        SM.ApplicationExit(false);
        fprintf('  SAP2000 instance closed.\n');
    else
        fprintf('  Leaving SAP2000 running (model was already open).\n');
    end

    nColsFinal = 0;
    if ~isempty(colForces.Axial)
        nColsFinal = size(colForces.Axial,1) / (2 * nCombos);
    end
    fprintf('Extraction complete.\n');
    fprintf('  Columns processed: %d  (combos: %d)\n', nColsFinal, nCombos);
    fprintf('  Walls processed:   %d\n', size(wallData, 1));
end % end main

% -------------------------------------------------------------------------
function [P, M2, M3, V2, V3] = frameForcesForCombo(frameName, Name_combo)
% FRAMEFORCESFORCOMBO  Return (P, M2, M3) at bottom/top, and max-abs V2, V3,
%                      for the FIRST combo in Name_combo that yields a match.
%
%   P, M2, M3 : 2-vector [bottom, top]  (bottom resolved by z-order)
%   V2, V3    : scalar max-abs over the matched stations
    found = false;
    comboNorm = strtrim(Name_combo);

    for c = 1:numel(comboNorm)
        combo = comboNorm{c};
        [ret, nRes, ~, ~, ~, ~, LoadCase, ~, ~, ...
         Pv, V2v, V3v, ~, M2v, M3v] = ...
            SM.Results.FrameForce(frameName, SM.eItemTypeElm.ObjectElm);
        if ret ~= 0 || nRes == 0, continue; end
        if ischar(LoadCase), LoadCase = {LoadCase}; end

        caseNorm = cellfun(@strtrim, LoadCase, 'UniformOutput', false);
        hitAll = find(strcmpi(caseNorm, strtrim(combo)));
        if isempty(hitAll)
            stripCombo = @(s) regexprep(s, '^COMBO:\s*', '', 'ignorecase');
            caseStripped = cellfun(stripCombo, caseNorm, 'UniformOutput', false);
            hitAll = find(strcmpi(caseStripped, stripCombo(strtrim(combo))));
        end
        if isempty(hitAll), continue; end
        hit = hitAll;

        P  = [Pv(hit(1)),   Pv(hit(end))];
        M2 = [M2v(hit(1)),  M2v(hit(end))];
        M3 = [M3v(hit(1)),  M3v(hit(end))];
        V2 = max(abs(V2v(hit)));
        V3 = max(abs(V3v(hit)));
        found = true;

        [~, p1, p2] = SM.FrameObj.GetPoints(frameName);
        [~,~,~,z1] = SM.PointObj.GetCoordCartesian(p1);
        [~,~,~,z2] = SM.PointObj.GetCoordCartesian(p2);
        if z1 > z2
            P  = fliplr(P);
            M2 = fliplr(M2);
            M3 = fliplr(M3);
        end
        break;
    end
    if ~found
        P = [NaN NaN]; M2 = [NaN NaN]; M3 = [NaN NaN];
        V2 = NaN; V3 = NaN;
    end
end

% ------------------------------ Unit helpers (unchanged) ----------------
function [colForceU, colMomentU, wallForceU, wallMomentU, wallStressU] = ...
    getModelUnitStrings()
    unitsEnum = SM.GetDatabaseUnits();
    switch unitsEnum
        case SM.eUnits.lb_in_F
            colForceU='lb'; colMomentU='lb-in'; wallForceU='lb/in'; wallMomentU='lb-in/in'; wallStressU='psi';
        case SM.eUnits.lb_ft_F
            colForceU='lb'; colMomentU='lb-ft'; wallForceU='lb/ft'; wallMomentU='lb-ft/ft'; wallStressU='psf';
        case SM.eUnits.kip_in_F
            colForceU='kip'; colMomentU='kip-in'; wallForceU='kip/in'; wallMomentU='kip-in/in'; wallStressU='ksi';
        case SM.eUnits.kip_ft_F
            colForceU='kip'; colMomentU='kip-ft'; wallForceU='kip/ft'; wallMomentU='kip-ft/ft'; wallStressU='ksf';
        case SM.eUnits.kN_mm_C
            colForceU='kN'; colMomentU='kN-mm'; wallForceU='kN/mm'; wallMomentU='kN-mm/mm'; wallStressU='MPa';
        case SM.eUnits.kN_m_C
            colForceU='kN'; colMomentU='kN-m'; wallForceU='kN/m'; wallMomentU='kN-m/m'; wallStressU='kPa';
        case SM.eUnits.kN_cm_C
            colForceU='kN'; colMomentU='kN-cm'; wallForceU='kN/cm'; wallMomentU='kN-cm/cm'; wallStressU='kPa';
        case SM.eUnits.kgf_mm_C
            colForceU='kgf'; colMomentU='kgf-mm'; wallForceU='kgf/mm'; wallMomentU='kgf-mm/mm'; wallStressU='kgf/mm^2';
        case SM.eUnits.kgf_m_C
            colForceU='kgf'; colMomentU='kgf-m'; wallForceU='kgf/m'; wallMomentU='kgf-m/m'; wallStressU='kgf/m^2';
        case SM.eUnits.kgf_cm_C
            colForceU='kgf'; colMomentU='kgf-cm'; wallForceU='kgf/cm'; wallMomentU='kgf-cm/cm'; wallStressU='kgf/cm^2';
        case SM.eUnits.N_mm_C
            colForceU='N'; colMomentU='N-mm'; wallForceU='N/mm'; wallMomentU='N-mm/mm'; wallStressU='MPa';
        case SM.eUnits.N_m_C
            colForceU='N'; colMomentU='N-m'; wallForceU='N/m'; wallMomentU='N-m/m'; wallStressU='Pa';
        case SM.eUnits.N_cm_C
            colForceU='N'; colMomentU='N-cm'; wallForceU='N/cm'; wallMomentU='N-cm/cm'; wallStressU='Pa';
        case SM.eUnits.Ton_mm_C
            colForceU='tonf'; colMomentU='tonf-mm'; wallForceU='tonf/mm'; wallMomentU='tonf-mm/mm'; wallStressU='tonf/mm^2';
        case SM.eUnits.Ton_m_C
            colForceU='tonf'; colMomentU='tonf-m'; wallForceU='tonf/m'; wallMomentU='tonf-m/m'; wallStressU='tonf/m^2';
        case SM.eUnits.Ton_cm_C
            colForceU='tonf'; colMomentU='tonf-cm'; wallForceU='tonf/cm'; wallMomentU='tonf-cm/cm'; wallStressU='tonf/cm^2';
        otherwise
            colForceU='?'; colMomentU='?'; wallForceU='?'; wallMomentU='?'; wallStressU='?';
            warning('Unknown unit system enum: %d', unitsEnum);
    end
end

function geom = getShellGeometry(elm_name)
    geom = struct('Name', elm_name, 'Points', {{}}, 'Coords', [], ...
                  'Centroid', [], 'LocalAxes', [], ...
                  'ParallelTo', '', 'NormalTo', '', ...
                  'IsVertical', false, 'IsHorizontal', false);
    [ret, NumberPoints, PointNames] = SM.AreaElm.GetPoints(elm_name);
    if ret ~= 0 || NumberPoints < 3, return; end
    if ischar(PointNames), PointNames = {PointNames}; end
    geom.Points = PointNames;
    N = numel(PointNames);
    Coords = zeros(N, 3);
    for p = 1:N
        [ret, xp, yp, zp] = SM.PointElm.GetCoordCartesian(PointNames{p});
        if ret == 0, Coords(p, :) = [xp, yp, zp]; end
    end
    geom.Coords   = Coords;
    geom.Centroid = mean(Coords, 1);
    [ret, Value] = SM.AreaElm.GetTransformationMatrix(elm_name);
    if ret ~= 0 || numel(Value) < 9, return; end
    T = reshape(Value, 3, 3);
    geom.LocalAxes = T;
    globalAxes = {'X','Y','Z'};
    [~, i1] = max(abs(T(:,1)));
    if isempty(i1), return; end
    geom.ParallelTo = globalAxes{i1};
    [~, i3] = max(abs(T(:,3)));
    if isempty(i3), return; end
    geom.NormalTo = globalAxes{i3};
    geom.IsVertical   = (i3 ~= 3);
    geom.IsHorizontal = (i3 == 3);
end

function geom = getColumnGeometry(frame_name)
    geom = struct('Name', frame_name, 'PointNames', {{}}, ...
                  'Coords', [], 'Centroid', [], 'Length', [], ...
                  'Direction', [], 'IsVertical', false);
    [ret, Point1, Point2] = SM.FrameObj.GetPoints(frame_name);
    if ret ~= 0, return; end
    geom.PointNames = {Point1, Point2};
    [ret1, x1, y1, z1] = SM.PointObj.GetCoordCartesian(Point1);
    [ret2, x2, y2, z2] = SM.PointObj.GetCoordCartesian(Point2);
    if ret1 ~= 0 || ret2 ~= 0, return; end
    geom.Coords = [x1, y1, z1; x2, y2, z2];
    v = geom.Coords(2,:) - geom.Coords(1,:);
    geom.Length    = norm(v);
    geom.Centroid  = mean(geom.Coords, 1);
    if geom.Length > 0
        geom.Direction = v / geom.Length;
        [~, imax] = max(abs(geom.Direction));
        geom.IsVertical = (imax == 3);
    end
end