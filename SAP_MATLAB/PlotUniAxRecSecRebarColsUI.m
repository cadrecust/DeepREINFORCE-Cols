function PlotUniAxRecSecRebarColsUI(axSection, axDiagram, ...
    CoordCorners, loadConditions, diagram, distrRebar, b, h, ...
    barDiamList, gamma, colnum)
% Same as PlotUniAxRecSecRebarCols, but draws into supplied axes.

% ---- Section plot ----
cla(axSection); hold(axSection, 'on');
CoordCorners(5,:) = CoordCorners(1,:);
x = CoordCorners(:,1);  y = CoordCorners(:,2);
plot(axSection, x, y, 'k');
xlabel(axSection, 'Width');
ylabel(axSection, 'Height');
title(axSection, sprintf('Rectangular Column Cross-Section\nMS-Column section %d', colnum));
axis(axSection, [-(b+20) b+20 -(h+5) h+5]);

% Rebar by diameter (same color scheme as the original)
diamList = [6 8 10 12 16 20 25 32 40 50];
colors = [1 0 0; 0 0 1; 0.494 0.184 0.556; 0 0.7 0.7; 0 0 0; ...
          1 0 1; 0.635 0.078 0.184; 0.85 0.325 0.098; ...
          0.466 0.674 0.188; 0.7 0 1];
for d = 1:numel(diamList)
    mask = (barDiamList(:) == diamList(d));
    if any(mask)
        plot(axSection, distrRebar(mask,1), distrRebar(mask,2), 'o', ...
            'MarkerFaceColor', colors(d,:), 'MarkerEdgeColor', colors(d,:), ...
            'DisplayName', sprintf('Bar Diam: %d', diamList(d)));
    end
end

% ---- Interaction diagram ----
cla(axDiagram); hold(axDiagram, 'on');
xd = diagram(:,2);  yd = diagram(:,1);
plot(axDiagram, xd, yd, 'k', 'DisplayName', 'Nominal');
xcond = abs(loadConditions(:,3));
ycond = loadConditions(:,2);
plot(axDiagram, xcond, ycond, 'ro', 'MarkerFaceColor', 'red', ...
    'DisplayName', 'Load Condition');
npts = numel(yd);
axis(axDiagram, [0 max([max(xcond)*1.2, diagram(fix(npts/2)+1,2)*2]) ...
                  diagram(1,1) diagram(npts,1)]);
xlabel(axDiagram, 'Flexure moment');
ylabel(axDiagram, 'Axial Force');
title(axDiagram, sprintf('Interaction diagram - MS-Column %d\nRotation: %.1f°', colnum, gamma));
grid(axDiagram, 'on');
end