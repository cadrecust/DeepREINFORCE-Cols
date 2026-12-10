% Agent_Optim_Multi_RC_Col_Sym_3Diam_Ex01
%------------------------------------------------------------------------
% PURPOSE 
%    To optimally design a retaining reinforced concrete wall.
%
%------------------------------------------------------------------------

% LAST MODIFIED: L.F.Veduzco    2023-07-03
% Copyright (c)  School of Engineering
%                HKUST
%------------------------------------------------------------------------

clc
clear all

switchPython('/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake/venv/bin/python');

%% Geometry
b=[350,400]; % cross-section width
h=[350,400]; % cross-section height
HCols=[3000,3000];

Ccy=50; % concrete cover on vertical direction
Ccx=50; 
d=h-Ccy; % effective cross-section height

fcu=[30,30];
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
loadConditions(:,:,1)=[1 -321.78e3 25e6   33e6;
                       2 -234e3    30.8e6 23.1e6]; % [nload, Pu, Mx, My] Col 1
loadConditions(:,:,2)=[1 -152.0e3  54e6   72e6;
                       2 -117e3    35.5e6 50.15e6]; % [nload, Pu, Mx, My] Col 2
loadConditions(:,:,3)=[1 -152.0e3  54e6   72e6;
                       2 -117e3    35.5e6 50.15e6]; % [nload, Pu, Mx, My] Col 2

ncols=size(loadConditions,3)-1;

for i=1:ncols
    Pui(:,i)=loadConditions(:,2,i);
    Muxi=loadConditions(:,3,i);
    Muyi=loadConditions(:,4,i);
    Mxyi(:,i)=sqrt(Muxi.^2+Muyi.^2);

end

%% Construction performance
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
perfManGroupSort=1/2000;
ucManGroupSort=2930+1197;

ucRebarMaterials = struct( ...
    'ucwire',        ucwire, ...
    'uclinks',       uclinks, ...
    'ucrebar',       ucrebar, ...
    'ucManCutBend',  ucManCutBend, ...
    'ucManTyeAssem', ucManTyeAssem, ...
    'ucLorry',       ucLorry, ...
    'ucManGroupSort',ucManGroupSort);

quantRebar = struct( ...
    'quantwire',  quantwire, ...r
    'quantlinks', quantlinks, ...
    'quantLorry', quantLorry);

perfManRebar = struct( ...
    'perfManCutBend',   perfManCutBend, ...
    'perfManTyeAssem',  perfManTyeAssem, ...
    'perfManGroupSort', perfManGroupSort);

ucfactors = struct( ...
    'ucRebarMaterials', ucRebarMaterials, ...
    'quantRebar',       quantRebar, ...
    'perfManRebar',     perfManRebar);

%% Optimization design function

nfigs=[2,3,4];
nloadsAgent=2;
NDbPreferences=[0,1,2];

[minTotalWeight,WeightCols,minAsRebarCols,Diam3,Nb3Cols,CSrebarCols,...
SeqCostRebar,CostRebarCols,NAxyCols,MrCols,PrCols,StrcEffCols,diagOptCols,distrRebarSecs,...
barDiamList,RebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamAgent(b,h,fcu,[Ccx,Ccy],fy,...
rebarAvailable([4:end]',:),loadConditions,pmin,pmax,HCols,ws,ucfactors,...
nloadsAgent,NDbPreferences,1,[1,2,3],nfigs);
%-------------------------------------------------------------------------