% Optimization design of rebar per column group (composed of different multi-story
% column lines)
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
dvs=10; % diameter of shear reinforcement

Es=200e3; % elastic modulus of steel reinforcement
rebarAvailable=[1 6;
                2 8;
                3 10;
                4 12;
                5 16;
                6 20;
                7 25;
                8 32;
                9 40]; % mm^2  (available commercial diameter sizes)

pmin=0.008; % min steel ratio
pmax=0.04; % max steel ratio

fy=500; % yield stress of steel reinforcement
ws=7.85e-6; % unit weight of steel reinforcement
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
    'quantwire',  quantwire, ...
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

%% Loads
    
matFiles = { ...
    'DesignForcesResultsCG1.mat', ...
    'DesignForcesResultsGC2.mat' };

[groupings, tensors] = ProcessDesignForcesByGroup(matFiles);
for g = 1:numel(tensors)
    % tensors{g} is [nLoads × 4 × nStories × nLinesForThisGroup]
    % Reshape into the [nLoads_total × 4 × nStories] cube your agent expects,
    % stacking all column lines of the group along dim 1.
    L = tensors{g};
    [nL, ~, nS, nLn] = size(L);
    Lstacked = zeros(nL*nLn, 4, nS);
    for k = 1:nLn
        Lstacked((k-1)*nL + (1:nL), :, :) = L(:,:,:,k);
    end
    loadConditions=Lstacked;
    ncols=size(loadConditions,3)-1;
    nMSCols=size(loadConditions,4);
    loadConditions(:,:,end+1)=loadConditions(:,:,end);
    
    %% Optimization design function

    nfigs=[];
    [minTotalWeight,WeightCols,minAsRebarCols,Diam3,Nb3Cols,CSrebarCols,...
    SeqCostRebar,CostRebarCols,NAxyCols,MrCols,PrCols,StrcEffCols,diagOptCols,distrRebarSecs,...
    barDiamList,RebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamPSO(b,h,fcu,Ccx,Ccy,fy,...
    rebarAvailable([5:end]',:),loadConditions(:,:,:),pmin,pmax,HCols,ws,ucfactors,...
    0,[],nfigs);
end

