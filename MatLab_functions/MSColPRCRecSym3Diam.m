function [EffCols,MrCols,PrCols,CSMultiCols,AsCols,distrRebarCols,ListDiamCols,...
    RebarLowCol2Cut,WsCols,CostRebarCols,SeqCostRebarCols,DiagramsCols,...
    NeutrAxCols,nb3Cols,cutColHistory,constr]=MSColPRCRecSym3Diam(b,h,Cc,...
    nb3Col1,db3,HCols,ws,fy,fcu,loadConditions,ucfactors,rebarAvailable,...
    sepMin,sepMax,pmin,pmax)

ncols=max(length(b));
distrRebarCols=cell(1,ncols+1);
ListDiamCols=cell(1,ncols+1);
RebarLowCol2Cut=cell(1,ncols+1);
cutColHistory=zeros(1,ncols+1);

Ccx=Cc(1);
Ccy=Cc(2);

dvs=10;

%% Construction performance
ucwire=ucfactors.ucRebarMaterials.ucwire;
uclinks=ucfactors.ucRebarMaterials.uclinks;
ucrebar=ucfactors.ucRebarMaterials.ucrebar;
ucManTyeAssem=ucfactors.ucRebarMaterials.ucManTyeAssem;
ucManCutBend=ucfactors.ucRebarMaterials.ucManCutBend;
ucLorry=ucfactors.ucRebarMaterials.ucLorry;
ucManGroupSort=ucfactors.ucRebarMaterials.ucManGroupSort;

quantwire=ucfactors.quantRebar.quantwire;
quantlinks=ucfactors.quantRebar.quantlinks;
quantLorry=ucfactors.quantRebar.quantLorry;

perfManCutBend=ucfactors.perfManRebar.perfManCutBend;
perfManTyeAssem=ucfactors.perfManRebar.perfManTyeAssem;
perfManGroupSort=ucfactors.perfManRebar.perfManGroupSort;

Es=fy/0.00217;
ab1=db3(1).^2*pi/4;
ab2=db3(2).^2*pi/4;
ab3=db3(3).^2*pi/4;

%% Initial values for iteration
nb3Cols(1,:)=nb3Col1;
nb(1)=nb3Cols(1,1)+2*nb3Cols(1,2)+2*nb3Cols(1,3);
nb1=nb3Cols(1,1);
nb2=nb3Cols(1,2);
nb3=nb3Cols(1,3);

%% Counter of restriction violation
constr=0;

%% Constraint checking
amin=pmin*b(1)*h(1);
amax=pmax*b(1)*h(1);
AsCols(1)=nb1*ab1+2*nb2*ab2+2*nb3*ab3;

if any([AsCols(1)<amin,AsCols(1)>amax])
    constr = constr + 1 ;
end

%% Distribution of rebars
[distrRebarCols{1},ListDiamCols{1},sephor1,sepver1]=distrRebarSym3Cols...
    (b(1),h(1),[Ccx,Ccy],nb,nb2,nb3,db3(1),db3(2),db3(3),dvs);

if all([sephor1<sepMin,sepver1<sepMin])
    constr= constr +1;
end           

if all([sephor1>sepMax,sepver1>sepMax])
    constr= constr +1;
end  

%% Structural efficiency

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramsCols{1},...
rotdispositionRebar,rotSection,NeutrAxCols(1)]=multiDiagAxisColRecSym3Diam...
(b(1),h(1),loadConditions(:,:,1),db3,80,fy,fcu(1),Es,4,nb2,nb3,distrRebarCols{1});

EffCols(1)=tabEff(iloadmax,5);
PrCols(1)=tabEff(iloadmax,3);
MrCols(1)=tabEff(iloadmax,4);

if all([EffCols(1)>=1])
    constr= constr +1;
end

if constr>0
    EffCols=zeros(1,ncols+1);
    MrCols=zeros(1,ncols+1);
    PrCols=zeros(1,ncols+1);
    CSMultiCols=zeros(1,1);
    AsCols=zeros(1,ncols+1);
    distrRebarCols=cell(1,ncols+1);
    DiagramsCols=cell(1,ncols+1);
    ListDiamCols=cell(1,ncols+1);
    RebarLowCol2Cut=cell(1,ncols+1);
    NeutrAxCols=zeros(1,ncols);
    WsCols=zeros(1,ncols)+1e15;
    CostRebarCols=zeros(1,3);
    SeqCostRebarCols=zeros(3,ncols);
    nb3Cols=zeros(ncols+1,3);
    return;
end

for i=2:ncols
    
    %% Cuts, based on pure structural resistance efficiency
    dbcol=b(i-1)-b(i);
    dhcol=h(i-1)-h(i);
    
    [AsCols(i),nb3Cols(i,:),EffCols(i),PrCols(i),MrCols(i),DiagramsCols{i},...
    NeutrAxCols(i),distrRebarCols{i},RebarLowCol2Cut{i-1},ListDiamCols{i},...
    cutFeasible]=OptimAsCutsMSColsRec(b(i),h(i),dbcol,dhcol,fcu(i),fy,...
    nb3Cols(i-1,:),db3,loadConditions(:,:,i),distrRebarCols{i-1},sepMax,pmin,pmax);

    cutColHistory(i-1)=cutFeasible;
    nb(i)=nb3Cols(i,1)+2*nb3Cols(i,2)+2*nb3Cols(i,3);
    
    %% Rebar usage, considering cuts
    Hcol=HCols(i-1);
    fculow=fcu(i-1);
    WsCols(1,i-1)=WeightRebarMFColsRec(nb3Cols(i-1,:),nb3Cols(i,:),db3,ws,...
                                    Hcol,fculow);
end
%% Cuts, based on pure structural resistance efficiency
% This is for the top of the last column
[AsCols(ncols+1),nb3Cols(ncols+1,:),EffCols(ncols+1),PrCols(ncols+1),...
MrCols(ncols+1),DiagramsCols{ncols+1},NeutrAxCols(ncols),distrRebarCols{ncols+1},...
RebarLowCol2Cut{ncols},ListDiamCols{ncols+1},cutFeasible]=OptimAsCutsMSColsRec...
(b(ncols),h(ncols),0,0,fcu(ncols),fy,nb3Cols(ncols,:),db3,loadConditions(:,:,ncols+1),...
distrRebarCols{ncols},sepMax,pmin,pmax);

cutColHistory(ncols)=cutFeasible;

nb(ncols+1)=nb3Cols(ncols+1,1)+2*nb3Cols(ncols+1,2)+2*nb3Cols(ncols+1,3);

%% Final column
%% Rebar usage, considering cuts

Hcol=HCols(ncols);

WsCols(1,ncols)=WeightRebarMFColsRec(nb3Cols(ncols,:),nb3Cols(ncols+1,:),db3,ws,Hcol,fcu(ncols));

RebarLowCol2Cut{ncols+1}=zeros(size(ListDiamCols{ncols+1},1),1);

%% Waste
% Cut waste as multi-story column with PRC

[netWaste,usedLengthStock,wasteLengthStock,wasteStockDb,numStocksUsed,orderedDbUsed,...
	LbDb,NNDb]=cutWasteRebarMSColsRecPRC(nb3Cols,db3,12000,HCols,fcu);

%% Overall constructability & Cost
[CSMultiCols(1),CS1,CS2,CS1Col,CS2Col]=CSRebarMultiColsRec3DSymN(b,h,db3,...
                    nb3Cols,min(rebarAvailable(:,2)),sepMin,Cc);

% Construction cost, considering constructability with cuts
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);
					  
UCostLaborRebarWaste=UCostRebarWaste(ucManGroupSort,ucLorry,...
                                    quantLorry,perfManGroupSort);
									
CostLaborWasteRebar=UCostLaborRebarWaste*netWaste*sum(WsCols);
CostLaborRebar=(UCost-ucrebar)*sum(WsCols);
CostRebarLabor=CostLaborRebar+CostLaborWasteRebar;

CostRebarMaterial=ucrebar*(1+netWaste)*sum(WsCols);
CostRebarCols(1,1)=CostRebarMaterial+CostRebarLabor;
CostRebarCols(1,2)=CostRebarMaterial;
CostRebarCols(1,3)=CostRebarLabor;

% Sequential cost
netWasteCol=netWaste/ncols;
for i=1:ncols
    UCostSeq(i)=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1Col(i),...
                      ucManTyeAssem,perfManTyeAssem/CS2Col(i));
    
    SeqCostLaborWasteRebar(i)=UCostLaborRebarWaste*netWasteCol*WsCols(i);
    SeqCostLaborRebar(i)=(UCostSeq(i)-ucrebar)*WsCols(i);
    SeqCostRebarMaterial(i)=ucrebar*(1+netWasteCol)*WsCols(i); % material cost
    SeqCostRebarLabor(i)=SeqCostLaborRebar(i)+SeqCostLaborWasteRebar(i); % labor cost
    SeqCostRebarCols(1,i)=SeqCostRebarMaterial(i)+SeqCostRebarLabor(i);
    SeqCostRebarCols(2,i)=SeqCostRebarMaterial(i);
    SeqCostRebarCols(3,i)=SeqCostRebarLabor(i);
end

end
