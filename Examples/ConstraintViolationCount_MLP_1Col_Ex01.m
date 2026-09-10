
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
WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];
WfaConstr=[WND,WNB,WDS,WNC];

j=0;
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
    if all([poc100>=10,poc100<=50])
        
        j = j + 1 ;
        %% Optimization design
        AoTBCols=extractdata(YTestMLPTB(j));
        AoLRCols=extractdata(YTestMLPLR(j));
        Ao2Cols = [AoTBCols,AoLRCols];
        if any([b<=500,h<=500])
            db3ColsIdx=[ceil(rand(1,3)*4)];
        elseif any([b>500,h>500])
            db3ColsIdx=[ceil(rand(1,3)*ndiam)];
        end
        %db3ColsIdx=[ceil(rand(1,3)*ndiam)];
    
        t1=datetime;
        
        [bestAs(j,1),WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
        bestMr,bestEff(j,1),bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible(j),...
        constrViolationCount(j),constrViolationHist(j,:)]=SADesignMLPColRCSym3DiamElm(b,h,...
        HCols,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
        WfaConstr,db3ColsIdx,Ao2Cols,1);
        
        %{
        [bestAs(j,1),WeightCol,Diam3,Nb3Cols,bestCS,bestCostRebar,sepRebarXY,bestcxy,...
        bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,isfeasible(j)]=...
        SAOptMLPColRCSymElmLS(b,h,HCols,fcu,Ccx,Ccy,fy,rebarAvailable,...
        loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao2Cols,0,1);
        %}
        t2=datetime;
    
        ti=seconds(t2-t1);
        tv(j)=ti;

        if isfeasible(j)
            k=k+1;
            AsMLP(k,1)=bestAs(j,1);
        end
    end
end

meanTime=mean(tv)
bestEff=nonzeros(bestEff);
AverageEff=mean(bestEff)


TotalNumberDesigns = j
NonfeasibleDesigns=sum(constrViolationCount>=1)
NonfeasibleDesigns2=sum(constrViolationCount>=2)
NonfeasibleDesigns3=sum(constrViolationCount>=3)
NConstrViolation=[length(nonzeros(constrViolationHist(:,1))),...
                  length(nonzeros(constrViolationHist(:,2))),...
                  length(nonzeros(constrViolationHist(:,3))),...
                  length(nonzeros(constrViolationHist(:,4))),...
                  length(nonzeros(constrViolationHist(:,5)))];


NonfeasibleDesigns=sum(isfeasible==false)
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
