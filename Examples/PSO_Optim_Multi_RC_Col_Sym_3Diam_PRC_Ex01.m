% PSO_Optim_Multi_RC_Col_Sym_3Diam_Ex01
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
b=[350,350,350]; % cross-section width
h=[400,400,400]; % cross-section height
HCols=[3000,3000,3000];

Ccy=50; % concrete cover on vertical direction
Ccx=50; 
d=h-Ccy; % effective cross-section height

fcu=[30,30,30];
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
                9 40]; % mm^2

pmin=0.008;
pmax=0.04;

fy=500;
ws=7.85e-6;

%% Loads
loadConditions(:,:,1)=[1 -18.3873e4 8.3930e7 6.6283e7]; % [nload, Pu, Mx, My] Col 1
loadConditions(:,:,2)=[1 -18.3873e4 8.3930e7 6.6283e7]; % [nload, Pu, Mx, My] Col 2
loadConditions(:,:,3)=[1 -36.7878e4 5.5917e7 4.6127e7 ]; % [nload, Pu, Mx, My] Col 3 bottom
loadConditions(:,:,4)=[1 -55.1808e4 4.3361e7 3.4964e7]; % [nload, Pu, Mx, My] Col 3 top
%{
loadConditions(:,:,1)=[1 -55.1808e4 4.3361e7 3.4964e7]; % [nload, Pu, Mx, My] Col 1
loadConditions(:,:,2)=[1 -36.7878e4 5.5917e7 4.6127e7 ]; % [nload, Pu, Mx, My] Col 2
loadConditions(:,:,3)=[1 -18.3873e4 8.3930e7 6.6283e7 ]; % [nload, Pu, Mx, My] Col 3 bottom
loadConditions(:,:,4)=[1 -18.3873e4 8.3930e7 6.6283e7]; % [nload, Pu, Mx, My] Col 3 top
%}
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
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

nfigs=[2,3,4,5];
[minTotalWeight,WeightCols,minAsRebarCols,Diam3,Nb3Cols,CSrebarCols,...
CostRebarCols,NAxyCols,MrCols,StrcEffCols,diagOptCols,distrRebarSecs,...
barDiamList,RebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamPSO(b,h,fcu,Ccx,Ccy,fy,...
rebarAvailable([5:end]',:),loadConditions,pmin,pmax,HCols,ws,ucfactors,...
WfaConstr,1,[1,2,3],nfigs);
