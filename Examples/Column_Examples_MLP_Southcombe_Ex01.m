
clc
clear all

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

paramMLPColsTB=load("MLP_Cols_TB_10000.mat");
paramMLPColsLR = load("MLP_Cols_LR_10000.mat");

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

% Constructability factors
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

%% Process data for training, validation and testing

[sclTest1,XTest]=dataTrainMLP(X);
[sclTest2,XTest2]=dataTrainMLP(X);

%% Testing
YTestMLPTB = modelMLP(paramMLPColsTB.parameters,XTest);
YTestMLPTB = YTestMLPTB.*sclTest1;

YTestMLPLR = modelMLP(paramMLPColsLR.parameters,XTest);
YTestMLPLR = YTestMLPLR.*sclTest2;

%% Optimization design

nColumn=3;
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

AoTBCols=extractdata(YTestMLPTB(nColumn));
AoLRCols=extractdata(YTestMLPLR(nColumn));
Ao2Cols = [AoTBCols,AoLRCols];

nfigs=[2];
[As,WeightCols,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible]=...
SAOptMLPColRCSym3DiamElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable([5:9]',:),...
loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao2Cols,0,1);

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
