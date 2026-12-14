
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
Cc=[50,50];

%% Loads
loadConditions(:,:,1)=[1 -18.3873e4 8.3930e7 6.6283e7]; % [nload, Pu, Mx, My] Col 1
loadConditions(:,:,2)=[1 -18.3873e4 8.3930e7 6.6283e7]; % [nload, Pu, Mx, My] Col 2
loadConditions(:,:,3)=[1 -36.7878e4 5.5917e7 4.6127e7 ]; % [nload, Pu, Mx, My] Col 3 bottom
loadConditions(:,:,4)=[1 -55.1808e4 4.3361e7 3.4964e7]; % [nload, Pu, Mx, My] Col 3 top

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

%% Optimization design function

nfigs=[2,3,4,5];
secs2Plt=[1,2,3,4];

db1=20;
db2=16;
db3=16;
nb2=2;
nb3=2;
dbc(1,:)=[db1,db2,db3];

nbc=[4,nb2,nb3];
[sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(1,:)),20);
col=1;
%% Objective function
[EffCols(col,:),MrCols(col,:),CSMultiCol(col,:),AsCol(col,:),distRebarCols(col,:),...
ListDiamCols(col,:),RebarLowCol2Cut(col,:),WsCols(col,:),CostRebarCols(col,:),...
SeqCostRebarCols(:,:,col),DiagramCols(col,:),NeutrAxCols(col,:),nbCols(:,:,col),...
cutHistCols(col,:),constr(col)]=MSColPRCRecSym3Diam(b,h,Cc,nbc,dbc(col,:),...
HCols,ws,fy,fcu,loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,...
pmin,pmax);

performance(col,1)=CostRebarCols(col,1);

bestPerformance=performance(col,1);
bestWeight=WsCols(col,:);
bestdbc=dbc(col,:);
bestnb3=nbCols(:,:,col);
bestDiagram=DiagramCols(col,:);
bestcxy=NeutrAxCols(col,:);
bestEff=EffCols(col,:);
bestMr=MrCols(col,:);
bestCS=CSMultiCol(col,1);
bestAs=AsCol(col,:);
bestRebarLowCol2Cut=RebarLowCol2Cut(col,:);
bestlistDiamRebar=ListDiamCols(col,:);
bestDistrRebar=distRebarCols(col,:);
bestCostRebar=CostRebarCols(col,:);
bestSeqCostRebarCols=SeqCostRebarCols(:,:,col);
bestCutHist=cutHistCols(col,:);
ncols=length(b);
if constr(1)==0 && isempty(secs2Plt)==0
    nsecs=length(secs2Plt);
    for col=1:nsecs
        if col>ncols
            idxCol=ncols;
        else
            idxCol=col;
        end
        sec=secs2Plt(col);
        Mux=loadConditions(1,3,sec);
        Muy=loadConditions(1,4,sec);
        alpha=rad2deg(atan(Mux/Muy));
        if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
            gamma=(90-alpha)+180;
        elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
            gamma=90-alpha; % This is the angle for the section to be rotated at
                            % so that the resultant moment of Mx and My is now Mx'
        end

        CoordCorners=[0.5*b(idxCol) 0.5*h(idxCol);
                     0.5*b(idxCol) -0.5*h(idxCol);
                     -0.5*b(idxCol) -0.5*h(idxCol);
                     -0.5*b(idxCol) 0.5*h(idxCol)];
        
        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(:,:,col),...
          cell2mat(bestDiagram(1,col)),cell2mat(bestDistrRebar(1,col)),b(idxCol),h(idxCol),...
          cell2mat(bestlistDiamRebar(1,col)),gamma,nfigs(col),sec)
    end
end