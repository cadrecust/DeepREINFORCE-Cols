function [idxMaxLoadCols,EffCols,MrCols,CSMultiCols,AsCols,distrRebarCols,ListDiamCols,...
    RebarLowCol2Cut,WsCols,CostRebarCols,DiagramsCols,NeutrAxCols,nb4Cols,...
    cutColHistory,constr]=MSColPRCRecAsym4Diam(b,h,Cc,nb4Col1,db4,HCols,...
    ws,fy,fcu,loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,pmin,...
    pmax,WfaConstr)

ncols=max(size(b));
distrRebarCols=cell(1,ncols+1);
ListDiamCols=cell(1,ncols+1);
RebarLowCol2Cut=cell(1,ncols+1);
cutColHistory=zeros(1,ncols+1);

WND=WfaConstr(1);
WNB=WfaConstr(2);
WDS=WfaConstr(3);
WNC=WfaConstr(4);

Ccx=Cc(1);
Ccy=Cc(2);

dbmin=rebarAvailable(1,2);

dvs=10;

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

Es=fy/0.00217;
ab1=db4(1).^2*pi/4;
ab2=db4(2).^2*pi/4;
ab3=db4(3).^2*pi/4;
ab4=db4(4).^2*pi/4;

%% Initial values for iteration
nb4Cols(1,:)=nb4Col1;
nb(1)=nb4Cols(1,1)+nb4Cols(1,2)+nb4Cols(1,3)+nb4Cols(1,4);
nb1=nb4Cols(1,1);
nb2=nb4Cols(1,2);
nb3=nb4Cols(1,3);
nb4=nb4Cols(1,4);

%% Counter of restriction violation
constr=0;

%% Constraint checking
amin=pmin*b(1)*h(1);
amax=pmax*b(1)*h(1);
AsCols(1)=nb1*ab1+nb2*ab2+nb3*ab3+nb4*ab4;

if any([AsCols(1)<amin,AsCols(1)>amax])
    constr = constr + 1 ;
end

%% Distribution of rebars
[distrRebarCols{1},ListDiamCols{1},sephor1,sephor2,sepver1,sepver2,...
  sepMaxHor,sepMaxVer]=distrRebarAsym4Cols(b(1),h(1),[Ccx,Ccy],nb1,nb2,...
  nb3,nb4,db4(1),db4(2),db4(3),db4(4),dvs);

if all([sephor1<sepMin,sephor2<sepMin,sepver1<sepMin,sepver2<sepMin])
    constr= constr +1;
end           

if all([sepMaxHor>sepMax,sepMaxVer>sepMax])
    constr= constr +1;
end  

%% Structural efficiency

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramsCols{1},...
rotdispositionRebar,rotSection,NeutrAxCols(1)]=multiDiagAxisColRecAsym4Diam...
(b(1),h(1),loadConditions(:,:,1),db4,80,fy,fcu(1),Es,nb1,nb2,nb3,nb4,...
distrRebarCols{1});

idxMaxLoadCols(1)=iloadmax;
EffCols(1)=tabEff(iloadmax,5);
PrCols(1)=tabEff(iloadmax,3);
MrCols(1)=tabEff(iloadmax,4);

if all([EffCols(1)>=1])
    constr= constr +1;
end

if constr>0
    EffCols=zeros(1,ncols+1);
    MrCols=zeros(1,ncols+1);
    CSMultiCols=zeros(1,ncols+1);
    AsCols=zeros(1,ncols+1);
    distrRebarCols=cell(1,ncols+1);
    DiagramsCols=cell(1,ncols+1);
    ListDiamCols=cell(1,ncols+1);
    RebarLowCol2Cut=cell(1,ncols+1);
    NeutrAxCols=zeros(1,ncols);
    WsCols=zeros(1,ncols)+1e15;
    CostRebarCols=zeros(1,ncols+1);
    nb4Cols=zeros(ncols+1,4);
    idxMaxLoadCols=zeros(1,ncols+1);
    return;
end

for i=2:ncols
    %% Cuts, based on pure structural resistance efficiency
    dbcol=b(i-1)-b(i);
    dhcol=h(i-1)-h(i);
    [AsCols(i),nb4Cols(i,:),idxMaxLoadCols(i),EffCols(i),PrCols(i),MrCols(i),...
    DiagramsCols{i},NeutrAxCols(i),distrRebarCols{i},RebarLowCol2Cut{i-1},...
    ListDiamCols{i},cutFeasible]=OptimAsCutsMSColsRecAsym4D(b(i),h(i),dbcol,...
    dhcol,fcu(i),fy,nb4Cols(i-1,:),db4,loadConditions(:,:,i),distrRebarCols{i-1},...
    sepMax,pmin,pmax);

    cutColHistory(i-1)=cutFeasible;
    nb(i)=nb4Cols(i,1)+nb4Cols(i,2)+nb4Cols(i,3)+nb4Cols(i,4);
    %% Constructability metric of the system, considering cuts
    
    bpxy=b(i-1)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
    nbmaxY=(bpxy+sepMin)/(sepMin+dbmin);
    nbmaxX=(bpxy+sepMin)/(sepMin+dbmin);
    [CSMultiCols(i-1),CS1,CS2]=CSRebarMSColsRec4DiamAsym(db4,min(rebarAvailable(:,2)),...
        nb4Cols(i-1,:),nb4Cols(i,:),nbmaxX,nbmaxY,WND,WNB,WDS,WNC);
    
    %% Rebar usage, considering cuts
    Hcol=HCols(i-1);
    fculow=fcu(i-1);
    WsCols(1,i-1)=WeightRebarMFColsRec4Diam(nb4Cols(i-1,:),nb4Cols(i,:),db4,ws,...
                                    Hcol,fculow);
    performance(i-1)=WsCols(1,i-1);
    
    %% Construction cost, considering constructability with cuts
    UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                          ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                          ucManTyeAssem,perfManTyeAssem/CS2);
    
    CostRebarCols(1,i-1)=UCost*WsCols(1,i-1);
end
%% Cuts, based on pure structural resistance efficiency
% This is for the top of the last column

[AsCols(ncols+1),nb4Cols(ncols+1,:),idxMaxLoadCols(ncols+1),EffCols(ncols+1),...
PrCols(ncols+1),MrCols(ncols+1),DiagramsCols{ncols+1},NeutrAxCols(ncols),...
distrRebarCols{ncols+1},RebarLowCol2Cut{ncols},ListDiamCols{ncols+1},...
cutFeasible]=OptimAsCutsMSColsRecAsym4D(b(ncols),h(ncols),0,0,fcu(ncols),fy,...
nb4Cols(ncols,:),db4,loadConditions(:,:,ncols+1),distrRebarCols{ncols},sepMax,...
pmin,pmax);

cutColHistory(ncols)=cutFeasible;

nb(ncols+1)=nb4Cols(ncols+1,1)+nb4Cols(ncols+1,2)+...
            nb4Cols(ncols+1,3)+nb4Cols(ncols+1,4);

%% Final column
% Constructability metric of the system, considering cuts

bpxy=b(ncols)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
nbmaxY=(bpxy+sepMin)/(sepMin+dbmin);
nbmaxX=(bpxy+sepMin)/(sepMin+dbmin);
[CSMultiCols(ncols),CS1,CS2]=CSRebarMSColsRec4DiamAsym(db4,min(rebarAvailable(:,2)),...
    nb4Cols(ncols,:),nb4Cols(ncols+1,:),nbmaxX,nbmaxY,WND,WNB,WDS,WNC);

%% Rebar usage, considering cuts

Hcol=HCols(ncols);

WsCols(1,ncols)=WeightRebarMFColsRec4Diam(nb4Cols(ncols,:),nb4Cols(ncols+1,:),db4,ws,Hcol,fcu(ncols));

% Construction cost, considering constructability with cuts
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);

CostRebarCols(1,ncols)=UCost*WsCols(1,ncols);

RebarLowCol2Cut{ncols+1}=ones(size(ListDiamCols{ncols+1},1),1);

%% Overall constructability & Cost

[CSMultiCols(ncols+1),CS1,CS2]=CSRebarMSColsRec4DiamAsymN(b,h,db4,nb4Cols,min(rebarAvailable(:,2)),sepMin,Cc,...
                                           WND,WNB,WDS,WNC);
                                       
% Construction cost, considering constructability with cuts
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);
                  
CostRebarCols(1,ncols+1)=UCost*sum(WsCols);
