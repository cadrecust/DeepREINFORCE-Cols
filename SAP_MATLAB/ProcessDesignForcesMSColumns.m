function [columnLinesGrouping,AxialMSCol,MxMSCol,MyMSCol,VxMSCol,VyMSCol] = ...
    ProcessDesignForcesMSColumns(nameDataFileFromSAPModel, nameFileFromBIM)
% ProcessDesignForcesMSColumns
%   Group extracted column elements into column lines (plan position) and
%   order the elements within each line from bottom to top (by story).
%
%   INPUTS:
%     nameDataFileFromSAPModel - path to .mat file saved by the GUI.
%                                Must contain 'colData'.
%     nameFileFromBIM          - path to the BIM file (kept for future use;
%                                not used yet).
%
%   OUTPUT:
%     columnLinesGrouping - 1 x nColumnLines cell array. Each cell holds a
%                           column vector of indices k (1..ncolumnElem)
%                           such that colData(k, 7:8) equals the same
%                           (x_idx, y_idx), sorted by story (colData(k,6))
%                           ascending (bottom -> top).
%
%   colData format (ncolumnElem x 8):
%     col 1: max |Axial|
%     col 2: max |M2|
%     col 3: max |M3|
%     col 4: max |V2|
%     col 5: max |V3|
%     col 6: story index (1 = bottom)
%     col 7: x_idx (column line position in X, 1 = leftmost)
%     col 8: y_idx (column line position in Y, 1 = frontmost)
%
%   See also: ExtractDesignForcesModelSAP2000, SAP2000_ForceExtractor_GUI

    %% ---- 1. Load extracted data ----
    S = load(nameDataFileFromSAPModel);
    if ~isfield(S, 'colData') || isempty(S.colData)
        error('File "%s" does not contain a valid ''colData'' array.', ...
              nameDataFileFromSAPModel);
    end
    colData = S.colData;
    colForces = S.colForces;

    ncolumnElem = size(colData, 1);

    %% ---- 2. Identify unique column lines (x_idx, y_idx pairs) ----
    % Each row of colData has a pair (x_idx, y_idx). Lines are the unique
    % combinations of the two, ignoring story (that's what makes it a
    % "line" rather than a "column element").
    xyPairs     = colData(:, 7:8);
    [uniqueXY, ~, groupID] = unique(xyPairs, 'rows', 'stable');
    ncolumnLines = size(uniqueXY, 1);

    %% ---- 3. Build the grouping cell array ----
    columnLinesGrouping = cell(1, ncolumnLines);
    AxialMSCol = cell(1, ncolumnLines);
    MxMSCol = cell(1, ncolumnLines);
    MyMSCol = cell(1, ncolumnLines);
    VxMSCol = cell(1, ncolumnLines);
    VyMSCol = cell(1, ncolumnLines);
    for iLine = 1:ncolumnLines
        % Row indices in colData belonging to this line
        idx = find(groupID == iLine);

        % Sort by story (column 6), ascending = bottom -> top
        [~, order] = sort(colData(idx, 6), 'ascend');
        idx = idx(order);

        columnLinesGrouping{iLine} = idx(:);   % column vector
        AxialMSCol{iLine} = colForces.Axial(idx, 1);
        MxMSCol{iLine} = colForces.M2(idx, 1);
        MyMSCol{iLine} = colForces.M3(idx, 1);
        VxMSCol{iLine} = colForces.V2(idx, 1);
        VyMSCol{iLine} = colForces.V3(idx, 1);
    end

    %% ---- 4. Optional diagnostic ----
    fprintf('ProcessDesignForcesMSColumns:\n');
    fprintf('  Elements        : %d\n', ncolumnElem);
    fprintf('  Column lines    : %d\n', ncolumnLines);
    fprintf('  Stories (max)   : %d\n', max(colData(:, 6)));
    fprintf('  Distinct x_idx  : %d\n', max(colData(:, 7)));
    fprintf('  Distinct y_idx  : %d\n', max(colData(:, 8)));
end