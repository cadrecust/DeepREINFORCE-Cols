
clear all
clc
%% Load data (test data)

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

AoC = DR(:,10).*DR(:,13).^2*pi/4;
AoTB = DR(:,11).*DR(:,14).^2*pi/4;
AoLR = DR(:,12).*DR(:,15).^2*pi/4;

%% Identifier of model
DATASIZE='N_10000'; % this parameter indicates the size of the data with 
                    % which the model was trained. It is an identifier of which model to choose.

% Folder where my trained models are located at (weights, scalers, etc)
MODELS_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

gathanDir = fullfile(MODELS_DIR, 'GAT_HAN1');
xgbDir = fullfile(MODELS_DIR, 'XGBoost_As');
gatDir = fullfile(MODELS_DIR, 'GAT'); % For the XGBoost
fy=500;
pmin=0.008;
pmax=0.04;
ws=7.85e6;
HCols=4000;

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

YTest=[];
labelsTest=[];
i=0;
k=0;
n1=1;
n2=n;
for i=n1:n2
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

    loadConditions=[1 Pu Mux Muy]; %Kg-cm (flexure)
    %% Prediction HAN1
    Ao3Cols(i,:) = predictGATHAN1(DR(i,[1:9]), DATASIZE, gathanDir, gatDir, xgbDir);
    
    %% Optimization design
    %db3Cols(i,:)=DR(i,[13:15]);
    
    if any([b<=500,h<=500])
        db3ColsIdx(i,:)=[ceil(rand(1,3)*4)];
    elseif any([b>500,h>500])
        db3ColsIdx(i,:)=[ceil(rand(1,3)*ndiam)];
    end
    
    db3Cols(i,:)=[rebarAvailable(db3ColsIdx(i,1),2),...
             rebarAvailable(db3ColsIdx(i,2),2),...
             rebarAvailable(db3ColsIdx(i,3),2)];
    
    t1=datetime;

    [bestAs(i,1),WeightCol,Diam3(i,:),Nb3Cols(i,:),bestCS,bestCostRebar,sepRebarXY,bestcxy,...
    bestMr,bestEff(i,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible(i),...
    constrViolationCount(i),constrViolationHist(i,:)]=SADesignGNNColRCSym3DiamElm(b,h,...
    HCols,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
    db3Cols(i,:),Ao3Cols(i,:),1);
    
    t2=datetime;

    ti=seconds(t2-t1);
    tv(i)=ti;

    if isfeasible(i)
        k=k+1;
        AsHAN(k,1)=bestAs(i,1);
    end
    YTest=[YTest;Ao3Cols(i,:)'];

    As3Cols(i,1)=Diam3(i,1).^2*pi/4*Nb3Cols(i,1);
    As3Cols(i,2)=Diam3(i,2).^2*pi/4*2*Nb3Cols(i,2);
    As3Cols(i,3)=Diam3(i,3).^2*pi/4*2*Nb3Cols(i,3);
    
    ACols(i,:) = [AoC(i,1),2*AoTB(i,1),2*AoLR(i,1)];
    labelsTest=[labelsTest;ACols(i,:)'];
end

meanTime=mean(tv)
bestEff=nonzeros(bestEff);
AverageEff=mean(bestEff)

TotalNumberDesigns = i
NonfeasibleDesigns=sum(constrViolationCount>=1)
NonfeasibleDesigns2=sum(constrViolationCount>=2)
NonfeasibleDesigns3=sum(constrViolationCount>=3)
NConstrViolation=[length(nonzeros(constrViolationHist(:,1))),...
                  length(nonzeros(constrViolationHist(:,2))),...
                  length(nonzeros(constrViolationHist(:,3))),...
                  length(nonzeros(constrViolationHist(:,4)))];

NonfeasibleDesigns=sum(isfeasible==false)


% Option 1: corners are added to BOTH top/bottom and left/right
mre = [];
mae = [];
YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:n
    i1=(i-1)*3+1;
    i2=(i)*3;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Ypred(i,:)=YTest([i1:i2]',1)';
    
    % Top / bottom (half corners + top/bottom)
    Aopt1 = 0.5*Ytl(i,1) + Ytl(i,2);
    Apred1 = 0.5*Ypred(i,1) + Ypred(i,2);

    % Left / right (half corners + left/right)
    Aopt2 = 0.5*Ytl(i,1) + Ytl(i,3);
    Apred2 = 0.5*Ypred(i,1) + Ypred(i,3);

    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);
    [MRE2, MAE2] = computeErrors(Aopt2, Apred2);

    mre = [mre; MRE1; MRE2];
    mae = [mae; MAE1; MAE2];
    
    YAo1=[YAo1; dlarray([Aopt1],"BC")];
    Ypvt1=[Ypvt1; dlarray([Apred1],"BC")];
    YAo2=[YAo2; dlarray([Aopt2],"BC")];
    Ypvt2=[Ypvt2; dlarray([Apred2],"BC")];
end
MRE = mean(mre);
MAE = mean(mae);
disp('MRE - Top/Bottom + Left/Right (half corners)')
disp(MRE)
disp('MAE - Top/Bottom + Left/Right (half corners, mm^2)')
disp(MAE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

YAo2=extractdata(YAo2);
Ypvt2=extractdata(Ypvt2);
[BT2]=MLR2([[YAo2],[Ypvt2]],0);
YPT2=BT2(1).*[YAo2];

if BT2(1)>1
    BT2(1)=1/BT2(1);
end

disp('R coefficient - Top/Bottom rebars')
disp(BT1(1))

disp('R coefficient - Left/Right rebars')
disp(BT2(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(13)
subplot(1,2,1)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y (mm^2)$',interpreter='latex')
ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
title({strcat('True vs Plain PIHAN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(13)
subplot(1,2,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y (mm^2)$',interpreter='latex')
ylabel('$\hat{Y} (mm^2)$',interpreter='latex')
title({strcat('True vs PIHAN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

%% Performance assessment - Total section

mre = [];
mae = [];
YAo1=dlarray([]);
Ypvt1=dlarray([]);
for i=1:n
    i1=(i-1)*3+1;
    i2=(i)*3;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Ypred(i,:)=YTest([i1:i2]',1)';
    
    % Whole section
    Aopt1 = Ytl(i,1) + Ytl(i,2) + Ytl(i,3);
    Apred1 = Ypred(i,1) + Ypred(i,2) + Ypred(i,3);

    [MRE1, MAE1] = computeErrors(Aopt1, Apred1);

    mre = [mre; MRE1];
    mae = [mae; MAE1];

    YAo1=[YAo1; dlarray([Aopt1],"BC")];
    Ypvt1=[Ypvt1; dlarray([Apred1],"BC")];
end
MRE = mean(mre);
MAE = mean(mae);
disp('MRE - Whole section')
disp(MRE)
disp('MAE - Whole section (mm^2)')
disp(MAE)

YAo1=extractdata(YAo1);
Ypvt1=extractdata(Ypvt1);
[BT1]=MLR2([[YAo1],[Ypvt1]],0);
YPT1=BT1(1).*[YAo1];

if BT1(1)>1
    BT1(1)=1/BT1(1);
end

disp('R coefficient - Whole section')
disp(BT1(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(11)
plot([0;YAo1],[0;Ypvt1],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo1],[0;YAo1],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo1],[0;YPT1],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT1(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Whole section'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);


lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE (Real areas)')
disp(lossTest)

%% Function appendix
function [B]=MLR2(D,inter)

n=length(D(:,1));
p=length(D(1,:));
if inter==1
    X=[ones(n,1),D(:,1:p-1)];
elseif inter==0
    X=[D(:,1:p-1)];
end
Y=D(:,p);

B=inv(X'*X)*X'*Y;
end

function [mre, mae] = computeErrors(Aopt, Apred)
    % Compute relative and absolute errors with safe handling of zero targets
    mae = abs(Aopt - Apred);
    if Aopt > 0
        mre = mae / Aopt;
    else
        if Apred > 0
            mre = 1;
        else
            mre = 0;
        end
    end
    if isdlarray(mre)
        mre = extractdata(mre);
    end
    if isdlarray(mae)
        mae = extractdata(mae);
    end
end

