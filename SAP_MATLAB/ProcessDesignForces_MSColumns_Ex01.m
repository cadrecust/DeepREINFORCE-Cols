
clc
clear all

[columnLinesGrouping,AxialMSCol,MxMSCol,MyMSCol,VxMSCol,VyMSCol] = ...
    ProcessDesignForcesMSColumns('DesignForcesResultsColumns.mat',...
    'Geom_Top_Columns.csv');