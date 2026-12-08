% =========================================================================
% MAIN PROGRAM: Extract Design Forces from SAP2000 Model
% =========================================================================
% This program calls extract_design_forces.m to extract design forces
% from columns and shear walls in a multi-story RC building.
% =========================================================================

%% Clean up workspace
clc;
clear;
close all;

%% Define paths
% Modify these paths according to your system
ProgramPath = 'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000.exe';
APIDLL_Path = 'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000v1.dll';

ModelName = 'MS_RC_Frame_ShearWall_Ex01.sdb';
Model_Path  = fullfile('C:\Users\luizv\OneDrive - HKUST Connect\PhD\PhD_Research\SAP2000_BIM\MS_RC_Frame_ShearWall_Ex01\',ModelName);

%% Define load combination(s) to extract
Name_combo = {'COMBO:ULS-1a'};  % Cell array of combination names

%% Define column section names
% These are the frame section property names assigned to columns
Names_columns = {'COLUMN_450X50'};  % Add more as needed

%% Define wall section names
% These are the area section property names assigned to walls
Names_walls = {'WALL_300'};  % Add more as needed
modelOpen=false;

%% Call the extraction function
fprintf('Starting force extraction...\n');
fprintf('  Model: %s\n', Model_Path);
fprintf('  Combinations: %s\n', strjoin(Name_combo, ', '));
fprintf('  Columns: %s\n', strjoin(Names_columns, ', '));
fprintf('  Walls: %s\n', strjoin(Names_walls, ', '));
fprintf('\n');

H_stories = [2500,3400,3200];
minXsepWalls=1500;
minYsepWalls=1500;
minXsepCols=100;
minYsepCols=100;

[colForces, wallForces,colData,wallData] = ExtractDesignForcesModelSAP2000...
(ProgramPath,APIDLL_Path, Model_Path, Name_combo, Names_columns, ...
Names_walls,H_stories,modelOpen, minXsepWalls, minYsepWalls, minXsepCols,...
minYsepCols);

%% Display Results
fprintf('\n========== EXAMPLE OF FORCES ON ONE COLUMN ==========\n');
fprintf('Format: [max_abs_value, element_ID, frame_name]\n\n');

if ~isempty(colForces.Axial)
    fprintf('Axial Force (P)=: %.2f %s\n', colForces.Axial(1,1), colForces.Units.Axial);
    fprintf('Moment 2-2 (M2): %.2f %s\n', colForces.M2(1,1), colForces.Units.M2);
    fprintf('Moment 3-3 (M3): %.2f %s\n', colForces.M3(1,1), colForces.Units.M3);
    fprintf('Shear 2-2 (V2): %.2f %s\n', colForces.V2(1,1), colForces.Units.V2);
    fprintf('Shear 3-3 (V3): %.2f %s\n', colForces.V3(1,1), colForces.Units.V3);
    
else
    fprintf('No column forces extracted.\n');
end

fprintf('\n========== EXAMPLE OF FORCES ON ONE WALL ==========\n');
fprintf('Format: [max_abs_value, element_ID, shell_name]\n\n');

if ~isempty(wallForces.F11)
    fprintf('F11 (Membrane Force): %.2f %s\n', wallForces.F11(1,1), wallForces.Units.F11);
    fprintf('F22 (Membrane Force): %.2f %s\n', wallForces.F22(1,1), wallForces.Units.F22);
    fprintf('M11 (Bending Moment): %.2f %s\n', wallForces.M11(1,1), wallForces.Units.M11);
    fprintf('M22 (Bending Moment): %.2f %s\n', wallForces.M22(1,1), wallForces.Units.M22);
    
else
    fprintf('No wall forces extracted.\n');
end

%% Save results to file (optional)
save('DesignForcesResults.mat', 'colForces', 'wallForces');
fprintf('\nResults saved to design_forces_results.mat\n');