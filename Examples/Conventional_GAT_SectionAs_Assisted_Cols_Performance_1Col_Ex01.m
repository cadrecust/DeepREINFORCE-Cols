
clear all
clc
%% PIGNN for optimization design of rebar in Rectangular Concrete columns

% Top-Bottom rebar 
% Note: Training this network is a computationally intensive task. To make 
% the example run quicker, this example skips the training step and loads 
% a pretrained network. To instead train the network, set the doTraining variable to true.

%% Load data
A=importdata('Enhanced_Data_HK_Nb_3Db_20000.xlsx');

DR1=A.data;

n=length(DR1(:,1));
subsize=3000;

idxSubData=ceil(rand(subsize,1)*n);
DR=DR1(idxSubData,:);

n=length(DR(:,1));

% Input features

X = DR(:,1:9);

%% Optimum total rebar area
[AsoPlainGNN,As3LabelTest] = predictAso(DR,10);

%% Testing

nGraphsTest=size(AsoPlainGNN,1)/3;

% Denormalize targets and outputs
for i=1:nGraphsTest
    i1=(i-1)*3+1;
    i2=(i)*3;
    labelsTest0(i1:i2,1) = As3LabelTest(i,:);
end
YTestHAN=AsoPlainGNN;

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

%% Optimization design function
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

j=0;
n1=1;
n2=nGraphsTest;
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
    
    %% Optimization design
    Ao3Cols=extractdata(YTestHAN([i1:i2],1)');

    [bestAs,WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,...
    sepRebarXY3,bestcxy3,bestMr3,bestEff3,bestDiagram3,bestDistrRebar3,bestlistDiamRebar3,...
    isfeasible3]=SAOptColRCSym3DiamPSOElm(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([4:10]',:),...
    loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,sum(Ao3Cols),0,1);

    bestAbi3=Diam3.^2*pi/4;
    if sum(bestAbi3)>0
        j = j + 1 ;
        j1=(j-1)*3+1;
        j2=j*3;

        bestAbC1=sum(Nb3Cols(1,1).*bestAbi3(1,1));
        bestAbTB1=sum(2*Nb3Cols(1,2).*bestAbi3(1,2));
        bestAbLR1=sum(2*Nb3Cols(1,3).*bestAbi3(1,3));
        
        YTest(j1:j2,1)=[bestAbC1,bestAbTB1,bestAbLR1]';
        
        % These are the estimations by surrogate: Ast3(i,:)=Ao3Cols(i,:);
        
        labelsTest(j1:j2,1) = labelsTest0(i1:i2,1);
    end
end
%% Assess performance
lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE on portion distribution of reinforcement')

disp(lossTest)
ntest = j;
%% Performance assessment - Per rebar group
numNodesGNN=3;

YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
YAo3=dlarray([]);
Ypvt3=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    Aopt1=sum([Ytl(i,1)]);
    Apred1=sum(Ypred(i,1));

    Aopt2=sum([Ytl(i,2)]);
    Apred2=sum(Ypred(i,2));

    Aopt3=sum([Ytl(i,3)]);
    Apred3=sum(Ypred(i,3));
    
    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,2)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,2)],"BC")];

    YAo3=[YAo3; dlarray([Ytl(i,3)],"BC")];
    Ypvt3=[Ypvt3; dlarray([Ypred(i,3)],"BC")];
end

lossTest = mse(YTest,labelsTest,DataFormat="BC");
disp('MSE')
disp(lossTest)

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

YAo3=extractdata(YAo3);
Ypvt3=extractdata(Ypvt3);
[BT3]=MLR2([[YAo3],[Ypvt3]],0);
YPT3=BT3(1).*[YAo3];

if BT3(1)>1
    BT3(1)=1/BT3(1);
end

disp('R coefficient - Corner rebars')
disp(BT1(1))

disp('R coefficient - Top - bottom rebars')
disp(BT2(1))

disp('R coefficient - Left - right rebars')
disp(BT3(1))

% Define pastel colors
pastel_gray = [0.663,0.663,0.663]; % #D3D3D3 for scatter points
pastel_green = [0.537,0.812,0.941]; % #B5EAD7 for fit line
pastel_orange = [0.992,0.761,0.506]; % #FDC281 for identity line

figure(9)
subplot(1,3,1)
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
    'Corners'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);


figure(9)
subplot(1,3,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(9)
subplot(1,3,3)
plot([0;YAo3],[0;Ypvt3],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo3],[0;YAo3],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo3],[0;YPT3],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT3(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])



%% Performance assessment - Per rebar boundary (top/bottom - left/right)
% Option 1

YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = Ytl(i,1) + Ytl(i,2) ;
    Apred1 = Ypred(i,1) + Ypred(i,2);

    % Left / right
    Aopt2=sum([Ytl(i,3)]);
    Apred2=sum(Ypred(i,3));

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1) + Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1) + Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,3)],"BC")];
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

figure(10)
subplot(1,2,1)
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
    'Top - Bottom'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);

figure(10)
subplot(1,2,2)
plot([0;YAo2],[0;Ypvt2],'o', 'Color', pastel_gray,'LineWidth',2)
hold on
plot([0;YAo2],[0;YAo2],'-', 'Color', pastel_orange,'LineWidth',2)
hold on
plot([0;YAo2],[0;YPT2],'-', 'Color', pastel_green,'LineWidth',2)
hold on
legend(strcat('Data ','R = ',num2str(BT2(1))),'Y=T','Fit')
xlabel('$Y$',interpreter='latex')
ylabel('$\hat{Y}$',interpreter='latex')
title({strcat('True Solution vs PIGNN ', ' solution:'),'Optimum rebar area of a Column',...
    'Left - right'},interpreter='latex') 
hold on
grid on
set(gca, 'Fontname', 'Times New Roman','FontSize',16);
axis([0 5100 0 6000])

% Option 2: corners are added to left and right

YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = Ytl(i,2) ;
    Apred1 = Ypred(i,2);

    % Left / right
    Aopt2=Ytl(i,1) + Ytl(i,3);
    Apred2=Ypred(i,1) + Ypred(i,3);

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([Ytl(i,1) + Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([Ypred(i,1) + Ypred(i,3)],"BC")];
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

figure(12)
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

figure(12)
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

% Option 3: corners are added to BOTH to the top and bottom as well as to
% the left and right

YAo1=dlarray([]);
Ypvt1=dlarray([]);
YAo2=dlarray([]);
Ypvt2=dlarray([]);
for i=1:ntest
    i1=(i-1)*3+1;
    i2=(i)*3;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Top / bottom
    Aopt1 = 0.5*Ytl(i,1) + Ytl(i,2) ;
    Apred1 = 0.5*Ypred(i,1) + Ypred(i,2);

    % Left / right
    Aopt2=0.5*Ytl(i,1) + Ytl(i,3);
    Apred2=0.5*Ypred(i,1) + Ypred(i,3);

    % R coefficient
    YAo1=[YAo1; dlarray([0.5*Ytl(i,1) + Ytl(i,2)],"BC")];
    Ypvt1=[Ypvt1; dlarray([0.5*Ypred(i,1) + Ypred(i,2)],"BC")];

    YAo2=[YAo2; dlarray([0.5*Ytl(i,1) + Ytl(i,3)],"BC")];
    Ypvt2=[Ypvt2; dlarray([0.5*Ypred(i,1) + Ypred(i,3)],"BC")];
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

%% Performance assessment - Per rebar boundary (Whole cross-section)

YAo1=dlarray([]);
Ypvt1=dlarray([]);
for i=1:ntest
    i1=(i-1)*numNodesGNN+1;
    i2=(i)*numNodesGNN;

    Ytl(i,:)=labelsTest([i1:i2]',1)';
    Yt(i,1)=sum(Ytl(i,:));
    
    Ypred(i,:)=YTest([i1:i2]',1)';
    Yp(i,1)=sum(Ypred(i,:));
    
    % Section
    Aopt1 = Ytl(i,1) + Ytl(i,2) + Ytl(i,3);
    Apred1 = Ypred(i,1) + Ypred(i,2) + Ypred(i,3);

    % R coefficient
    YAo1=[YAo1; dlarray([Ytl(i,1) + Ytl(i,2) + Ytl(i,3)],"BC")];
    Ypvt1=[Ypvt1; dlarray([Ypred(i,1) + Ypred(i,2) + Ypred(i,3)],"BC")];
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

%% Function appendix

function [adjacency,features] = preprocessDataAsPlainGNN(adjacencyData,...
                                                        XData)
    
    [adjacency, features] = preprocessPredictorsAsPlainGNN(adjacencyData,XData);
    
end

function [adjacency,features] = preprocessPredictorsAsPlainGNN(adjacencyData,XData)

    adjacency = sparse([]);
    features = [];
    numNodes=size(XData,1);
    numFeatures=size(XData,2);
    for i = 1:size(adjacencyData, 3)
        
        A = adjacencyData(1:numNodes,1:numNodes,i);
        X = XData(1:numNodes,1:numFeatures,i);
    
        % Append extracted data.
        adjacency = blkdiag(adjacency,A);
        features = [features; X];
    end

end


function Z = dropout(X,Probability,training)
    % During training: apply dropout with scaling
    if training
        % Generate dropout mask
        dropoutMask = (rand(size(X), 'like', X) > Probability);
        % Scale remaining activations
        scale = 1 / (1 - Probability);
        Z = X * scale .* dropoutMask;
    else
        Z = X;
    end
end

function y = elu(x)

y = max(0, x) + (exp(min(0, x)) -1);

end

function Y = GNNAsModel2FC1GAT2FC(parameters,X,A,numHeads)
    
    Z1= X * parameters.Embedding1.Weights + parameters.Embedding1.b;
    Z1 = relu(Z1) ;
    
    Z2= Z1 * parameters.Embedding2.Weights + parameters.Embedding2.b;
    Z2 = relu(Z2) ;

    weights1 = parameters.attn1.Weights;
    numHeadsAttention1 = numHeads.attn1;
    
    [Z3,~] = graphAttention(Z2,A,weights1,numHeadsAttention1,"cat");
    Z3  = elu(Z3) ;
    
    Z4= Z3 * parameters.Decoder1.Weights + parameters.Decoder1.b;
    Z4 = relu(Z4) ;

    Z5 = Z4 * parameters.Decoder2.Weights + parameters.Decoder2.b;
    Y = Z5 ;
end

function [outputFeatures,normAttentionCoeff] = graphAttention(inputFeatures,adjacency,weights,numHeads,aggregation)

% Split weights with respect to the number of heads and reshape the matrix to a 3-D array
szFeatureMaps = size(weights.linearWeights);
numOutputFeatureMapsPerHead = szFeatureMaps(2)/numHeads;
linearWeights = reshape(weights.linearWeights,[szFeatureMaps(1), numOutputFeatureMapsPerHead, numHeads]);
attentionWeights = reshape(weights.attentionWeights,[numOutputFeatureMapsPerHead, 2, numHeads]);

% Compute linear transformations of input features
value = pagemtimes(inputFeatures,linearWeights);

% Compute attention coefficients
query = pagemtimes(value, attentionWeights(:, 1, :));
key = pagemtimes(value, attentionWeights(:, 2, :));

attentionCoefficients = query + permute(key,[2, 1, 3]);
attentionCoefficients = leakyrelu(attentionCoefficients,0.2);

% Compute masked attention coefficients
mask = -10e9 * (1 - adjacency);
attentionCoefficients = attentionCoefficients + mask;

% Compute normalized masked attention coefficients
normAttentionCoeff = softmax(attentionCoefficients,DataFormat = "BCU");

% Normalize features using normalized masked attention coefficients
headOutputFeatures = pagemtimes(normAttentionCoeff,value);

% Aggregate features from multiple heads
if strcmp(aggregation, "cat")
    outputFeatures = headOutputFeatures(:,:);
else
    outputFeatures =  mean(headOutputFeatures,3);
end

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


function [Aso3,As3Label]=predictAso(X,nbatches)
    Ccx=50;
    Ccy=50;
    
    b = X(:,1);
    h = X(:,2);
    fcu=X(:,3);
    poc = X(:,4);
    Pu = X(:,5);
    ex = X(:,6);
    ey = X(:,7);
    Mx = X(:,8);
    My = X(:,9);
    
    exy = 0.5.*(ex+ey);
    Mxy = 0.5.*(Mx+My);
    Mxh=Mx./(h-Ccy);
    
    Myb=My./(b-Ccx);

    MxbMyh=0.5.*(Mxh+Myb);
    
    features1 = [MxbMyh, fcu,poc,Pu, exy, Mxy];  % node 1 = corners
    features2 = [Mxh,    fcu,poc,Pu, ex,  Mx];  % node 2 - top bottom
    features3 = [Myb,    fcu,poc,Pu, ey,  My];  % node 3 - left right
    
    %% Adjacency matrix
    % GNN architecture
    elements=[1 2 3;
              2 3 1];

    numNodesGNN=3;
    % Adjancency matrix
    adjacency = zeros(numNodesGNN);
    for i = 1:size(elements,2)
        % The following logic specifies each node in an element is connected to
        % each other node in that element.
        nodesForElement = elements(:,i);
        for node = nodesForElement
            adjacency(nodesForElement,node) = 1;
        end
    end
    paramGAT=load("GAT_As_Section_ColsRec3DSym_10000.mat");
    numHeadsGAT = load("nHeads_GAT_As_ColsRec3DSym_10000.mat");

    muX=[398174.858344065,...
         37.3404979943995,...
         21.7634148187391,...
         -939316.655471884,...
         195.558162415803,...
         183194887.291399];

    sigsqX=[124419852783.543,...
            31.1810413625376,...
            126.217545956510,...
            422580168039.955,...
            12745.5277796246,...
            3.25975037480910e+16];

    [ATest,XTest]=dataPlainGNN(features1,features2,features3,adjacency,...
                                numNodesGNN,muX,sigsqX);
    
    As3Label=[X(:,10).*X(:,13).^2*pi/4,...
              2*X(:,11).*X(:,14).^2*pi/4,...
              2*X(:,12).*X(:,15).^2*pi/4];
    
    n = size(X,1);
    % Batch partition
    ngraphsBatch=fix(n/nbatches);

    nnodesBatch=ngraphsBatch*3;
    Aso3 = dlarray([]);
    ds=cell(nbatches,1);
    for i=1:nbatches
        i1=(i-1)*nnodesBatch+1;
        i2=(i)*nnodesBatch;
    
        if i==nbatches
            ngraphsBatchFinal=n-(i-1)*ngraphsBatch;
            A = sparse([]);
            for j=1:ngraphsBatchFinal
                A = blkdiag(A,adjacency);
            end
            ds{i,1}=XTest(i1:end,:);
        else
            A = sparse([]);
            for j=1:ngraphsBatch
                A = blkdiag(A,adjacency);
            end
            ds{i,1}=XTest(i1:i2,:);
        end
        % Now call predict on the model object on each batch
        Aso3Batch = GNNAsModel2FC1GAT2FC(paramGAT.parameters,ds{i,1},A,numHeadsGAT.numHeads);
    
        Aso3 = cat(1, Aso3, Aso3Batch); 
    end

    muY1 = 1.438537056819454e+03;
    muY2 = 8.187367905704685e+02;
    muY3 = 5.279725464798103e+02;

    sigsqY1 = 2.250977331459643e+06;
    sigsqY2 = 1.307924239440582e+06;
    sigsqY3 = 4.835878972135258e+05;
    for i=1:n
        i1=(i-1)*3+1;
        i2=(i)*3;

        Aso3(i1,1) = Aso3(i1,1) * sqrt(sigsqY1) + muY1;
        Aso3(i1+1,1) = Aso3(i1+1,1) * sqrt(sigsqY2) + muY2;
        Aso3(i2,1) = Aso3(i2,1) * sqrt(sigsqY3) + muY3;
    end

end

function [ATest,XTest]=dataPlainGNN(features1,...
    features2,features3,adjacency,numNodesGNN,muX,sigsqX)

[numObservations,numFeatures]=size(features1);

%% Adjacency
adjacency=repmat(adjacency,[1,1,numObservations]);

DataX=zeros(numNodesGNN,numFeatures,numObservations);
for i=1:numObservations
    features=[features1(i,:);
              features2(i,:);
              features3(i,:)];

    DataX(:,:,i)=features;
end

%% Partition of data
idxTest=1:1:numObservations;
% node adjacency data
adjacencyDataTest = adjacency(:,:,idxTest);

% feature data
DataXTest = DataX(:,:,idxTest);

% Test partition
[ATest,XTest] = preprocessDataAsPlainGNN(adjacencyDataTest,DataXTest);

%% Normalizing on training data

XTest = (XTest - muX)./sqrt(sigsqX);
XTest = dlarray(XTest);
end
