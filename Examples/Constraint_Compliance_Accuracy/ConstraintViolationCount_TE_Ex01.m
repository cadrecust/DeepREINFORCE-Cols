
clear all
clc
%% Load data

% This dataset is my TEST data
DATA_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Datasets';
DATASET_FILE = fullfile(DATA_DIR, 'Enhanced_Data_HK_Nb_3Db_HAN.xlsx');
SHEET = 'N_1000';


% Read the specific sheet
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

% Input features

X = DR(:,1:9);

%% Process data for training, validation and testing
% Folder where my trained models are located at (weights, scalers, etc)
MODELS_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

DATASIZE='N_10000';
TEDir= fullfile(MODELS_DIR, 'TE_2Out');

%% One-shot surrogate-assisted optimization design

fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
HCol=4000;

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
design_case_study = 2; % (1) minimum As, (2) 
ND=2;
j=0;
k=0;
n1=1;
n2=n;
for i=n1:n2
    j=j+1;
    i1=(i-1)*3+1;
    i2=i*3;

    b=DR(i,1);
    h=DR(i,2);
    fcu=DR(i,3);
    poc100=DR(i,4);
    Pu=-poc100/100*0.45*b*h*fcu;
    ex=DR(i,6);
    ey=DR(i,7);
    Mux=abs(Pu*ex);
    Muy=abs(Pu*ey);
    
    
    t1=datetime;
    [AoTBLRCols] = predictTE_2Out(DR(i,[1:9]), DATASIZE, TEDir);
    loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)
    
    %% Optimization design
    if design_case_study==1 % design with minimum As
        [bestAs(j,1),WeightCol,Diam3(i,:),Nb3Cols(i,:),bestCS,bestCostRebar,...
        sepRebarXY,bestcxy,bestMr,bestEff(j,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,...
        isfeasible(j)]=SAOptMLColRCSym3DiamElmLS(b,h,HCol,fcu,Ccx,Ccy,fy,rebarAvailable,...
        loadConditions,pmin,pmax,ws,ucfactors,AoTBLRCols,0,1);

    elseif design_case_study==2
        if ND==1
            [bestAs(j,1),WeightCol,Diam3(i,:),Nb3Cols(i,:),bestCS,bestCostRebar,...
            sepRebarXY,bestcxy,bestMr,bestEff(j,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,...
            isfeasible(j)]=SAOptMLColRCSym1DiamElmLS(b,h,HCol,fcu,Ccx,Ccy,fy,rebarAvailable,...
            loadConditions,pmin,pmax,ws,ucfactors,AoTBLRCols,0,1);
        elseif ND==2
            [bestAs(j,1),WeightCol,Diam3(i,:),Nb3Cols(i,:),bestCS,bestCostRebar,...
            sepRebarXY,bestcxy,bestMr,bestEff(j,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,...
            isfeasible(j)]=SAOptMLColRCSym2DiamElmLS(b,h,HCol,fcu,Ccx,Ccy,fy,rebarAvailable,...
            loadConditions,pmin,pmax,ws,ucfactors,AoTBLRCols,0,1);
        end
    elseif design_case_study==3 % Db is given
        if any([b<=500,h<=500])
            db3ColsIdx(i,:)=[ceil(rand(1,3)*4)];
        elseif any([b>500,h>500])
            db3ColsIdx(i,:)=[ceil(rand(1,3)*ndiam)];
        end
        
        db3Cols(i,:)=[rebarAvailable(db3ColsIdx(i,1),2),...
                 rebarAvailable(db3ColsIdx(i,2),2),...
                 rebarAvailable(db3ColsIdx(i,3),2)];
        %db3ColsIdx=DR(i,[13:15]);
        [bestAs(j,1),WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
        bestMr,bestEff(j,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible(j),...
        constrViolationCount(j),constrViolationHist(j,:)]=SADesignMLColRCSym3DiamElm(b,h,...
        HCol,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
        db3Cols(i,:),AoTBLRCols,1);
    end
    t2=datetime;

    ti=seconds(t2-t1);
    tv(j)=ti;
    
    if isfeasible(j)
        k=k+1;
        AsTE(k,1)=bestAs(j,1);
    end
end

meanTime=mean(tv)
bestEff=nonzeros(bestEff);
AverageEff=mean(bestEff)

TotalNumberDesigns = j
if design_case_study==3 % a given diameter combination is provided
            
NonfeasibleDesigns=sum(constrViolationCount>=1)
NonfeasibleDesigns2=sum(constrViolationCount>=2)
NonfeasibleDesigns3=sum(constrViolationCount>=3)
NConstrViolation=[length(nonzeros(constrViolationHist(:,1))),...
                  length(nonzeros(constrViolationHist(:,2))),...
                  length(nonzeros(constrViolationHist(:,3))),...
                  length(nonzeros(constrViolationHist(:,4)))];

end
NonfeasibleDesigns=sum(isfeasible==false)
