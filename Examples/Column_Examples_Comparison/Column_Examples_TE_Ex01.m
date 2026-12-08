
clc
clear all

DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');

MODELS_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

DATASIZE='N_10000';
TEDir= fullfile(MODELS_DIR, 'TE_2Out');

bv=[300;250;350];
hv=[400;400;400];
Puv=-[950e3;1250e3;184e3];
Muxv=[95e6;104e6;83.93e6];
Muyv=[65e6;40e6;66.283e6];
fcuv=[30;30;30];
exv=abs(Muxv./Puv);
eyv=abs(Muyv./Puv);
pocv=0.45*fcuv.*bv.*hv;
ppocv=abs(Puv./pocv).*100;
DR = [bv,hv,fcuv,ppocv,Puv,exv,eyv,Muxv,Muyv];

% Input features

X = DR(:,1:9);

% Rebar data

fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
HCols=4000;

Ccx=50;
Ccy=50;

% Available commercial rebar diameters (in eight-of-an-inch)
                %type diam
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

%% PREDICT
[AoTBLRCols] = predictTE_2Out(X, DATASIZE, TEDir);
As_tb=AoTBLRCols(:,1);
As_lr=AoTBLRCols(:,2);

%% Optimization design

nColumn=2;
b=DR(nColumn,1);
h=DR(nColumn,2);
fcu=DR(nColumn,3);
poc100=DR(nColumn,4);
Pu=-poc100/100*0.45*b*h*fcu;
ex=DR(nColumn,6);
ey=DR(nColumn,7);
Mux=abs(Pu*ex);
Muy=abs(Pu*ey);

loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)

AoTBCols=(As_tb(nColumn));
AoLRCols=(As_lr(nColumn));
Ao2Cols = [AoTBCols,AoLRCols];

nfigs=[2];
[As,WeightCols,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible]=...
SAOptMLColRCSym3DiamElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([5:9]',:),...
loadConditions,pmin,pmax,ws,ucfactors,AoTBLRCols,0,1);

bestAbi3=Diam3.^2*pi/4;

bestAbC1=sum(Nb3Cols.*bestAbi3);
bestAbTB1=sum(2*Nb3Cols.*bestAbi3);
bestAbLR1=sum(2*Nb3Cols.*bestAbi3);

YTest=[bestAbC1,bestAbTB1,bestAbLR1];

Mux=loadConditions(1,3);
Muy=loadConditions(1,4);
alpha=rad2deg(atan(Mux/Muy));
if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
    gamma=(90-alpha)+180;
elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
    gamma=90-alpha; % This is the angle for the section to be rotated at
                    % so that the resultant moment of Mx and My is now Mx'
end

if bestAbC1>0
    CoordCorners=[0.5*b 0.5*h;
                 0.5*b -0.5*h;
                 -0.5*b -0.5*h;
                 -0.5*b 0.5*h];
    
    PlotUniAxRecSecRebarCols(CoordCorners,loadConditions,bestDiagram,...
                    bestDistrRebar,b,h,bestlistDiamRebar,...
                    gamma,2,nColumn)
end

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramCols,...
rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecSym3Diam...
(b,h,loadConditions,Diam3,80,fy,fcu,fy/0.00217,4,Nb3Cols(2),Nb3Cols(3),...
bestDistrRebar);

