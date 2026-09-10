
clear all
clc
%% PIGNN for optimization design of rebar in Rectangular Concrete columns

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_10000.xlsx');

paramMLPColsTB=load("MLP_Cols_TB_10000.mat");
paramMLPColsLR = load("MLP_Cols_LR_10000.mat");
DR1=A.data;

n=length(DR1(:,1));
subsize=n;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

n=length(DR(:,1));

% Input features

X = DR(:,1:9);
%% Process data for training, validation and testing

[sclTest1,XTest]=dataTrainMLP(X);
[sclTest2,XTest2]=dataTrainMLP(X);

%% Testing
YTestMLPTB = modelMLP(paramMLPColsTB.parameters,XTest);
YTestMLPTB = YTestMLPTB.*sclTest1;

YTestMLPLR = modelMLP(paramMLPColsLR.parameters,XTest);
YTestMLPLR = YTestMLPLR.*sclTest2;
    
%% One-shot surrogate-assisted optimization design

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
rebarAvailable=[4 12;
                5 16;
                6 20;
                7 25;
                8 32;
                9 40]; % mm^2
ndiam=size(rebarAvailable,1);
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

j=0;
n1=1;
n2=n;
for i=n1:n2
    i1=(i-1)*2+1;
    i2=i*2;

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
    
    YAs2(i,:) = [2*DR(i,11).*DR(i,14).^2*pi/4+0.5*DR(i,10).*DR(i,13).^2*pi/4,...
                 2*DR(i,12).*DR(i,15).^2*pi/4+0.5*DR(i,10).*DR(i,13).^2*pi/4];
    
    %% Optimization design
    AoTBCols=extractdata(YTestMLPTB(i));
    AoLRCols=extractdata(YTestMLPLR(i));
    Ao2Cols = [AoTBCols,AoLRCols];
    
    t1=datetime;
    %{
    [bestAs,WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
    bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible]=...
    SAOptMLPColRCSymElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([4:10]',:),...
    loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao2Cols,0,1);
    %}
    if any([b<=500,h<=500])
        db3ColsIdx=[ceil(rand(1,3)*4)];
    elseif any([b>500,h>500])
        db3ColsIdx=[ceil(rand(1,3)*ndiam)];
    end

    [bestAs,WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
    bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible,...
    constrViolationCount,constrViolationHist]=SADesignMLPColRCSym3DiamElm(b,h,...
    HCols,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
    WfaConstr,db3ColsIdx,Ao2Cols,1);
    t2=datetime;

    ti=seconds(t2-t1);
    tv(i)=ti;
    bestAbi3=Diam3.^2*pi/4;
    if isfeasible
        j = j + 1 ;
    
        j1=(j-1)*2+1;
        j2=j*2;
        bestAbC1=sum(Nb3Cols(1,1).*bestAbi3(1,1));
        bestAbTB1=sum(2*Nb3Cols(1,2).*bestAbi3(1,2));
        bestAbLR1=sum(2*Nb3Cols(1,3).*bestAbi3(1,3));
        
        YTest(j1:j2,1)=[bestAbTB1+0.5*bestAbC1,bestAbLR1+0.5*bestAbC1]';
        
        % These are the estimations by surrogate: Ast3(i,:)=Ao3Cols(i,:);
        
        labelsTest(j1:j2,1) = YAs2(i,:)';
    end
end
meanTime=mean(tv)
%% Assess performance

% Option 3: corners are added to BOTH to the top and bottom as well as to
% the left and right
ntest=j;

YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*2+1;
    i2=(i)*2;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Ypred(i,:)=YTest([i1:i2]',1)';
    
    % Top / bottom
    Aopt1 = Ytl(i,1) ;
    Apred1 = Ypred(i,1);

    % Left / right
    Aopt2=Ytl(i,2);
    Apred2=Ypred(i,2);

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1)],"BC")];

    YAo2=[YAo2; dlarray([ Ytl(i,2)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,2)],"BC")];
end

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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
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
title({strcat('True vs Plain GNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

%% Performance assessment - Whole cross-section

YAo1=dlarray([]);
Ypvt1=dlarray([]);
for i=1:ntest
    i1=(i-1)*2+1;
    i2=(i)*2;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Ypred(i,:)=YTest([i1:i2]',1)';
    
    % Section
    Aopt1 = Ytl(i,1) + Ytl(i,2) ;
    Apred1 = Ypred(i,1) + Ypred(i,2) ;

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1) + Ytl(i,2) ],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1) + Ypred(i,2) ],"BC")];
end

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
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Whole section'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

function Y = modelMLP(parameters,X)
    
    Z1 = X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = sigmoid(Z1);

    Z2 = Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = sigmoid(Z2);
    
    % Decoder layer 1
    Z3 = Z2 * parameters.Decoder1.Weights + parameters.Decoder1.b;

    Y = Z3 ;
end
function y = sigmoid(x)
    % SIGMOID Compute the sigmoid function
    %   y = SIGMOID(x) returns the sigmoid of each element in x
    %   The sigmoid function is defined as: 1/(1+exp(-x))
    
    y = 1 ./ (1 + exp(-x));
end


function [sclTest,XTest]=dataTrainMLP(X)

numObservations=length(X(:,1));
idxTest=1:1:numObservations;
%% Features
Cc=50;
b=X(:,1);
h=X(:,2);
fcu=X(:,3);
Pn=X(:,4);
Pu=X(:,5);
Mx=X(:,8);
My=X(:,9);

Pnorm=abs(Pu)./(b.*h.*fcu);
Mxh=Mx./(b.*h.^2.*fcu);
Myb=My./(h.*b.^2.*fcu);

features = [b./h, Cc./h, Pnorm, Mxh, Myb, Mxh.^2, Myb.^2];  %

%% Partition of data
% feature data
XTest = features(idxTest,:);

% target data

sclTest=(500./fcu(idxTest,:))./(b(idxTest,:).*h(idxTest,:));

% Convert to dlarray with BC format (B=batch, C=channels/features)

XTest = dlarray(XTest);
end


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

