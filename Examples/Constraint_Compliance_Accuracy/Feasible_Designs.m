
clear all
clc
%% Load data
% DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATA_DIR = 'C:/Users/lfver/OneDrive/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');

SHEET='N_1000';

%% Read the specific sheet
T = readtable(DATASET_FILE, 'Sheet', SHEET);

% Convert to numeric matrix (skip header row automatically)
DR1 = table2array(T);

% Optional: if some columns are non-numeric, use:
% DR1 = table2array(T(:, vartype('numeric')));

n = size(DR1, 1);
subsize = n;

idxSubData = ceil(rand(subsize, 1) * n);
DR = DR1(idxSubData, :);

n = size(DR, 1);

% Define raw features for pretrained GAT call (whose outputs are used for xgboost and for the model)
X = DR(:, 1:9);

%% Design parameters for reinforcement
fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
Hc=4000;

Ccx=50;
Ccy=50;

%% Rebar data
% Available commercial rebar diameters (in eight-of-an-inch)
                %type diam
rebarAvailable=[5 16;
                6 20;
                7 25;
                8 32;
                9 40]; % mm^2
ndiam = size(rebarAvailable,1);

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
j=0;
k=0;
n1=1;
n2=n;
for i=n1:n2

    b=DR(i,1);
    h=DR(i,2);
    fcu=DR(i,3);
    poc100=DR(i,4);
    Pu=-poc100/100*0.45*b*h*fcu;
    ex=DR(i,6);
    ey=DR(i,7);
    Mux=abs(Pu*ex);
    Muy=abs(Pu*ey);

    loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)

    j = j + 1 ;
    %% Optimization design
    if any([b<=500,h<=500])
        db3ColsIdx(i,:)=[ceil(rand(1,3)*4)];
    elseif any([b>500,h>500])
        db3ColsIdx(i,:)=[ceil(rand(1,3)*ndiam)];
    end
    %db3ColsIdx=[ceil(rand(1,3)*ndiam)];

    t1=datetime;

    [bestAs(j,1),WeightCol,Nb3Cols(j,:),CSrebar,CostRebar,sepRebarXY,NAxy,Mr,...
    bestEff(j,1),diagOpt,distrRebar,barDiamList,isfeasible(j,1)]=OptimDesignRCColSym3DNbPSO...
    (b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,db3ColsIdx(i,:),loadConditions,pmin,pmax,ws,...
    ucfactors,0,1);

    t2=datetime;

    ti=seconds(t2-t1);
    tv(j)=ti;
end

meanTime=mean(tv)
bestEff=nonzeros(bestEff);
AverageEff=mean(bestEff)

j=0;
AsFeasible=[];
NbFeasible=[];
for i=n1:n2
    if isfeasible(i,1)
        j=j+1;
        idxFeasible(j,1)=i;
        AsFeasible(j,1)=bestAs(i,1);
        NbFeasible(j,:)=Nb3Cols(i,:);
        DbFeasible(j,:)=[rebarAvailable(db3ColsIdx(i,1),2),...
                        rebarAvailable(db3ColsIdx(i,2),2),...
                        rebarAvailable(db3ColsIdx(i,3),2)];
    end
end
DR_Feasible=DR(idxFeasible,:);