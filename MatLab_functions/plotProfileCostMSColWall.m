function plotProfileCostMSColWall(Split_Sequence, CostRebarSplitSeq, ...
    CostLapSplice, CostRebarDbSeq, msgroup, TypeStruct, nfig)
% PLOTPROFILECOSTMSCOLUMN Plot cumulative construction cost profiles per column.
%
% Plots three cumulative cost curves (HKD) on the X-axis against the number
% of concrete columns on the Y-axis:
%   1. Cost of rebar split sequence only
%   2. Cost including lap splice
%   3. Cost including lap splice and rebar dowel/development length
%
% Inputs:
%   Split_Sequence     - Number of columns per segment
%   CostRebarSplitSeq  - Base rebar cost per segment
%   CostLapSplice      - Lap splice cost per segment
%   CostRebarDbSeq     - Rebar development/dowel cost per segment
%   nfig               - Figure number

    figure(nfig)
    hold on

    % Y-axis: cumulative number of columns (starts at 0)
    y = [0, cumsum(Split_Sequence)];

    % X-axis curves (per segment, before cumsum)
    n = numel(CostRebarSplitSeq);

    x1 = CostRebarSplitSeq;
    x2 = CostRebarSplitSeq;
    x3 = CostRebarSplitSeq;

    % Add lap splice and dowel costs to interior segments only
    if n > 2
        x2(1:n-1) = x2(1:n-1) + CostLapSplice(1:n-1);
        x3(1:n-1) = x3(1:n-1) + CostLapSplice(1:n-1) + CostRebarDbSeq(1:n-1);
    end

    % Cumulative sums (prepend 0 for alignment with y)
    X1 = [0, cumsum(x1)];
    X2 = [0, cumsum(x2)];
    X3 = [0, cumsum(x3)];

    plot(X1, y, 'LineWidth', 1.5)
    plot(X2, y, 'LineWidth', 1.5)
    plot(X3, y, 'LineWidth', 1.5)

    xlabel('Cumulative Construction Cost (HKD)')
    ylabel('Number of Concrete Columns')
    title({'Cummulative sequential construction cost of rebar', ...
                strcat('Multistory-', TypeStruct,'.', ' Group No:',num2str(msgroup))})

    legend({'Rebar (split seq.)', ...
            'Rebar + lap splice labor', ...
            'Rebar + lap splice labor + seq. labor effort'}, ...
        'Location', 'northeastoutside')

    grid on
    box on

    hold off
end