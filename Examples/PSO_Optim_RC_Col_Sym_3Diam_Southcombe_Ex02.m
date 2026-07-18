%------------------------------------------------------------------------
% PURPOSE 
%    To optimally design a retaining reinforced concrete wall.
%
%------------------------------------------------------------------------

% LAST MODIFIED: L.F.Veduzco    2023-07-03
% Copyright (c)  Faculty of Engineering
%                Autonomous University of Queretaro, Mexico
%------------------------------------------------------------------------

clc
clear all

%% Geometry
b=250; % cross-section width
h=400; % cross-section height

Ccy=50; % concrete cover on vertical direction
Ccx=50; 
d=h-Ccy; % effective cross-section height
Hc=3000;
fcu=30;
dvs=10;
bp=b-2*Ccx-2*dvs;
hp=h-2*Ccy-2*dvs;

Es=200e3;
rebarAvailable=[1 6;
                2 8;
                3 10;
                4 12;
                5 16;
                6 20;
                7 25;
                8 32;
                9 40
                10 50]; % mm^2

pmin=0.008;
pmax=0.04;

fy=500;
ws=7.85e-6;

%% Loads
loadConditions=[1 -125.0e4 10.4e7 4e7]; % [nload, Pu, Mx, My]

%% Construction performance
ucfactors=zeros(1,11);
ucwire=4.5;
uclinks=5;
ucrebar=6;
quantwire=0.05;
quantlinks=0.105;

ucLorry=880;
quantLorry=1/1000;

perfManCutBend=1/600;
ucManCutBend=1945;
ucManTyeAssem=2091;
perfManTyeAssem=1/200;

ucfactors(1)=ucwire;
ucfactors(2)=uclinks;
ucfactors(3)=ucrebar;
ucfactors(7)=quantwire;
ucfactors(8)=quantlinks;
ucfactors(4)=ucManCutBend;
ucfactors(6)=ucLorry;
ucfactors(9)=quantLorry;
ucfactors(10)=perfManCutBend;
ucfactors(5)=ucManTyeAssem;
ucfactors(11)=perfManTyeAssem;

%% Optimization design function
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.5];

[minAsRebar,bestWeight,Diam3,Nb3,CSrebar,CostRebar,sepRebarXY,NAxy,Mr,...
StrcEff,diagOpt,distrRebar,barDiamList,isFeasible]=OptimDesignRCColSym3DiamPSO...
(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,...
ucfactors,[WND,WNB,WDS,WNC],1,1);

Mux=loadConditions(1,3);
Muy=loadConditions(1,4);
alpha=rad2deg(atan(Mux/Muy));
if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
    gamma=(90-alpha)+180;
elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
    gamma=90-alpha; % This is the angle for the section to be rotated at
                    % so that the resultant moment of Mx and My is now Mx'
end

CoordCorners=[0.5*b 0.5*h;
             0.5*b -0.5*h;
             -0.5*b -0.5*h;
             -0.5*b 0.5*h];

PlotUniAxRecSecRebarCols(CoordCorners,loadConditions,...
                            diagOpt,distrRebar,b,h,barDiamList,gamma,1,1)