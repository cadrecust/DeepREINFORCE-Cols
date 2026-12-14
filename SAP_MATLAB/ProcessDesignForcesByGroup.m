function [groupings, tensors] = ProcessDesignForcesByGroup(matFiles)
% matFiles: cell array of paths, one per group.
% groupings{g}: 1 x nLines_g cell of row indices
% tensors{g}  : [nLoads_g x 4 x nStories_g x nLines_g]
    nGroups = numel(matFiles);
    groupings = cell(1, nGroups);
    tensors   = cell(1, nGroups);
    for g = 1:nGroups
        [groupings{g}, tensors{g}] = ProcessDesignForcesMSColumns(matFiles{g});
        fprintf('--- Group %d: %s ---\n', g, matFiles{g});
        fprintf('    nLoads = %d, nLines = %d, nStories = %d\n', ...
                size(tensors{g},1), size(tensors{g},4), size(tensors{g},3));
    end
end
function [columnLinesGrouping, loadConditions] = ...
    ProcessDesignForcesMSColumns(nameDataFileFromSAPModel)
% ProcessDesignForcesMSColumns
%   Read the .mat file produced by SAP2000_ForceExtractor_GUI and
%   assemble the 4-D tensor loadConditions(iLoad, 1:4, story, line)
%   used by SAC_OptimMultiCol_Sym3Diam_PRC_Ex01.m.
%
%   colForces.{Axial,M2,M3,V2,V3} are [nRows x 7] with:
%     1 = value
%     2 = story
%     3 = x_idx
%     4 = y_idx
%     5 = frame number (SAP element)
%     6 = pos   (1 = bottom, 2 = top,  0 = max-abs for V2/V3)
%     7 = combo index  (1..nCombos)
%
%   Load ordering (Option A):
%     iLoad = (ic - 1) * 2 + pos,    ic = 1..nCombos, pos = 1,2
%   so load 1 = combo1-bottom, load 2 = combo1-top,
%      load 3 = combo2-bottom, load 4 = combo2-top, ...
%
%   INPUTS:
%     nameDataFileFromSAPModel - path to the .mat file.
%
%   OUTPUTS:
%     columnLinesGrouping - 1 x nLines cell; entry i is the vector of
%                           colForces.Axial row indices for line i,
%                           sorted by [story, pos, combo].
%     loadConditions      - [nLoads x 4 x nStories x nLines] with
%                           nLoads = nCombos * 2.
%                           dim 2 = [load_i, Axial, M2, M3].
%                           Axial keeps sign; M2, M3 are abs().
%
%   Axial/M2/M3 are taken directly from colForces.*(:,1). For each
%   (line, story, combo, pos) that has a value in the file, the
%   corresponding slot in loadConditions is filled; slots with no
%   data remain 0.

    %% ---- 1. Load data ----
    [~,~,ext] = fileparts(nameDataFileFromSAPModel);
    if ~strcmpi(ext, '.mat')
        error('ProcessDesignForcesMSColumns reads only the .mat file.');
    end
    S = load(nameDataFileFromSAPModel);
    if ~isfield(S,'colForces') || isempty(S.colForces)
        error('File has no colForces.');
    end
    colForces = S.colForces;

    A  = colForces.Axial;
    M2 = colForces.M2;
    M3 = colForces.M3;
    nRows = size(A,1);
    assert(nRows > 0, 'colForces.Axial is empty.');
    assert(size(A,2) == 7, 'Expected colForces.Axial to have 7 columns.');
    assert(size(M2,1) == nRows && size(M3,1) == nRows, ...
        'Axial/M2/M3 row counts differ.');

    %% ---- 2. Grid of stories, lines, combos ----
    storyIdx = A(:,2);
    xIdx     = A(:,3);
    yIdx     = A(:,4);
    posIdx   = A(:,6);
    comboIdx = A(:,7);

    stories  = unique(storyIdx);
    nStories = numel(stories);

    xyPairs = [xIdx, yIdx];
    [uniqueXY, ~, lineOfRow] = unique(xyPairs, 'rows', 'stable');
    nLines  = size(uniqueXY, 1);

    combos  = unique(comboIdx);
    nCombos = numel(combos);

    %% ---- 3. Allocate tensor (nLoads = nCombos * 2) ----
    nLoads = nCombos * 2;
    loadConditions = zeros(nLoads, 4, nStories, nLines);
    columnLinesGrouping = cell(1, nLines);

    %% ---- 4. Build the tensor ----
    for iLine = 1:nLines
        rowsLine = find(lineOfRow == iLine);
        [~, ord] = sortrows([storyIdx(rowsLine), posIdx(rowsLine), comboIdx(rowsLine)]);
        columnLinesGrouping{iLine} = rowsLine(ord);

        for s = 1:nStories
            iStory = stories(s);
            for ic = 1:nCombos
                iCombo = combos(ic);
                for pos = 1:2
                    iLoad = (ic - 1) * 2 + pos;
                    mask = (lineOfRow == iLine) & ...
                           (storyIdx == iStory) & ...
                           (posIdx   == pos)    & ...
                           (comboIdx == iCombo);
                    if ~any(mask), continue; end
                    loadConditions(iLoad, 1, s, iLine) = iLoad;
                    loadConditions(iLoad, 2, s, iLine) = A(mask, 1);
                    loadConditions(iLoad, 3, s, iLine) = abs(M2(mask, 1));
                    loadConditions(iLoad, 4, s, iLine) = abs(M3(mask, 1));
                end
            end
        end

        loadConditions(:, :, s + 1, iLine) = loadConditions(:, :, s, iLine);
    end

    %% ---- 5. Diagnostics ----
    fprintf('ProcessDesignForcesMSColumns:\n');
    fprintf('  colForces.Axial rows : %d\n', nRows);
    fprintf('  Column lines         : %d\n', nLines);
    fprintf('  Stories              : %d\n', nStories);
    fprintf('  Combos in file       : %d\n', nCombos);
    fprintf('  Loads (nCombos*2)    : %d\n', nLoads);
    fprintf('  Tensor size          : %s\n', mat2str(size(loadConditions)));
    fprintf('  load_i = (ic-1)*2 + pos  (1=bot, 2=top per combo)\n');
    fprintf('  Dim-2 layout         : [load_i, Axial, M2, M3]\n');
end
