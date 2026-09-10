function [bestPerformance,bestWeight,bestdbc,bestnb3,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
isfeasible,constrViolationCount,constrViolationHist]=SADesignColRCSym3DiamElm...
(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
WfaConstr,db3IdxCols,Ao3Cols,colNo)
            
ncols=length(Hc);
WND=WfaConstr(1);
WNB=WfaConstr(2);
WDS=WfaConstr(3);
WNC=WfaConstr(4);

Es=fy/0.00217;

%% Construction performance
ucwire=ucfactors(1);
uclinks=ucfactors(2);
ucrebar=ucfactors(3);
quantwire=ucfactors(7);
quantlinks=ucfactors(8);
ucManCutBend=ucfactors(4);
ucLorry=ucfactors(6);
quantLorry=ucfactors(9);
perfManCutBend=ucfactors(10);
ucManTyeAssem=ucfactors(5);
perfManTyeAssem=ucfactors(11);

%% Optimization variables 
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
hpxy=max(h)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(hpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

%% Optimization process
isfeasible=false;

nb1=4;
db0=sqrt(Ao3Cols(1,1)/pi);
db1=assignDbAvailable(rebarAvailable,db0);
%db1=rebarAvailable(db3IdxCols(1),2);
db2=rebarAvailable(db3IdxCols(2),2);
db3=rebarAvailable(db3IdxCols(3),2);

k=1;
[sepMin(k,1),sepMax(k,1)]=sepMinMaxColsHK13(max([db1,db2,db3]),20);

bpxy=max(b)-2*Ccx-2*dvs-2*sepMin-2*db1;
hpxy=max(h)-2*Ccx-2*dvs-2*sepMin-2*db1;

nbmaxYCol=fix((hpxy+sepMin)/(sepMin+db3));
nbmaxXCol=fix((bpxy+sepMin)/(sepMin+db2));

nbminYCol=max([fix((hpxy+sepMax)/(sepMax+db3)),0]);
nbminXCol=max([fix((bpxy+sepMax)/(sepMax+db2)),0]);

ab1=db1^2*pi/4;
ab2=db2^2*pi/4;
ab3=db3^2*pi/4;

%nb2=max([min([fix((Ao3Cols(1,2)/2)/ab2),nbmaxXCol]),nbminXCol]);
%nb3=max([min([fix((Ao3Cols(1,3)/2)/ab3),nbmaxYCol]),nbminYCol]);

nb2=max([min([fix((Ao3Cols(1,2)/2)/ab2)]),nbminXCol]);
nb3=max([min([fix((Ao3Cols(1,3)/2)/ab3)]),nbminYCol]);
nb=nb1+2*nb2+2*nb3;

dbc(k,:)=[db1,db2,db3];
nbc(k,:)=[nb1,nb2,nb3];

%% Objective function
As(k,1)=4*ab1+2*nb2*ab2+2*nb3*ab3;
Ws(k,1)=WeightRebarMFColsRecElm(nbc(k,:),dbc(k,:),ws,Hc,fcu,ncols,colNo);
performance(k,1)=As(k,1);

[distRebarCols{k},ListDiamCols{k},sephor1(k,1),sepver1(k,1)]=...
    distrRebarSym3Cols(b,h,[Ccx,Ccy],nb,nb2,nb3,db1,db2,db3,dvs);

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramCols{k},...
rotdispositionRebar,rotSection,NeutrAx(k,1)]=multiDiagAxisColRecSym3Diam...
(b,h,loadConditions,dbc(k,:),80,fy,fcu,Es,4,nb2,nb3,distRebarCols{k});

Eff(k,1)=tabEff(iloadmax,5);
Pr(k,1)=tabEff(iloadmax,3);
Mr(k,1)=tabEff(iloadmax,4);

%% Constructability metric
[CS(k,1),CS1,CS2]=CSRebarSingleColsRec3DSym(dbc(k,:),max(rebarAvailable(:,2)),nb2,nb3,...
    nbmaxX,nbmaxY,WND,WNB,WDS,WNC);
                
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend*CS1,...
                      ucManTyeAssem,perfManTyeAssem*CS2);
CostRebar(k,1)=UCost*Ws(k,1); 

constrViolationCount = 0;
constrViolationHist=[];
if any([As(k,1)<b*h*pmin])
    constrViolationCount = constrViolationCount + 1;
    constrViolationHist=[constrViolationHist,1];
else
    constrViolationHist=[constrViolationHist,0];
end
if any([As(k,1)>b*h*pmax])
    constrViolationCount = constrViolationCount + 1;
    constrViolationHist=[constrViolationHist,2];
else
    constrViolationHist=[constrViolationHist,0];
end
if Eff(k,1)>1
    constrViolationCount = constrViolationCount + 1;
    constrViolationHist=[constrViolationHist,3];
else
    constrViolationHist=[constrViolationHist,0];
end
if any([sephor1(k,1)<sepMin(k,1),sepver1(k,1)<sepMin(k,1)])
    constrViolationCount = constrViolationCount + 1;
    constrViolationHist=[constrViolationHist,4];
else
    constrViolationHist=[constrViolationHist,0];
end
if any([sephor1(k,1)>sepMax(k,1),sepver1(k,1)>sepMax(k,1)])
    constrViolationCount = constrViolationCount + 1;
    constrViolationHist=[constrViolationHist,5];
else
    constrViolationHist=[constrViolationHist,0];
end

if all([constrViolationCount==0])
    bestPerformance=performance(k);
    bestWeight=Ws(k,1);
    bestdbc=dbc(k,:);
    bestnb3=nbc(k,:);
    bestDiagram=DiagramCols{k};
    bestcxy=NeutrAx(k,1);
    bestEff=Eff(k,1);
    bestMr=Mr(k,1);
    bestCS=CS(k,1);
    bestlistDiamRebar=ListDiamCols{k};
    bestDistrRebar=distRebarCols{k};
    sepRebarXY=[sephor1(k,1),sepver1(k,1)];
    bestCostRebar=CostRebar(k,1);
    
    isfeasible=true;
end

if isfeasible==0
    bestPerformance=1e10; % rebar volume (mm^3)
    bestWeight=0;
    bestdbc=zeros(1,3);
    bestnb3=zeros(1,3);
    bestDiagram=[];
    bestcxy=0;
    bestEff=0;
    bestMr=0;
    bestCS=0;
    bestlistDiamRebar=[];
    bestDistrRebar=[];
    sepRebarXY=0;
    bestCostRebar=0;
end
end

function db=assignDbAvailable(rebarAvailable,db0)

    nd=size(rebarAvailable,1);
    if db0<rebarAvailable(1,2)
        db=rebarAvailable(1,2);
    elseif db0>rebarAvailable(nd,2)
        db=rebarAvailable(nd,2);
    end
    
    for i=1:nd-1
        if all([rebarAvailable(i,2)<=db0,db0<=rebarAvailable(i+1,2)])
            db=rebarAvailable(i+1,2);
        end
    end
end