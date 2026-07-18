function [EffCols,MrCols,CSMultiCols,AsCols,distrRebarCols,ListDiamCols,...
    RebarLowCol2Cut,WsCols,CostRebarCols,DiagramsCols,NeutrAxCols,nb3Cols,...
    cutColHistory,constr]=MSColPRCRecSym3Diam(b,h,Cc,nb3Col1,db3,HCols,...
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
    CSMultiCols=zeros(1,ncols+1);
    AsCols=zeros(1,ncols+1);
    distrRebarCols=cell(1,ncols+1);
    DiagramsCols=cell(1,ncols+1);
    ListDiamCols=cell(1,ncols+1);
    RebarLowCol2Cut=cell(1,ncols+1);
    NeutrAxCols=zeros(1,ncols);
    WsCols=zeros(1,ncols)+1e15;
    CostRebarCols=zeros(1,ncols+1);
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
    %% Constructability metric of the system, considering cuts
    
    bpxy=b(i-1)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
    nbmaxY=(bpxy+sepMin)/(sepMin+dbmin);
    nbmaxX=(bpxy+sepMin)/(sepMin+dbmin);
    [CSMultiCols(i-1),CS1,CS2]=CSRebarMultiColsRec3DSym(db3,min(rebarAvailable(:,2)),...
        nb3Cols(i-1,:),nb3Cols(i,:),nbmaxX,nbmaxY,WND,WNB,WDS,WNC);
    
    %% Rebar usage, considering cuts
    Hcol=HCols(i-1);
    fculow=fcu(i-1);
    WsCols(1,i-1)=WeightRebarMFColsRec(nb3Cols(i-1,:),nb3Cols(i,:),db3,ws,...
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
[AsCols(ncols+1),nb3Cols(ncols+1,:),EffCols(ncols+1),PrCols(ncols+1),...
MrCols(ncols+1),DiagramsCols{ncols+1},NeutrAxCols(ncols),distrRebarCols{ncols+1},...
RebarLowCol2Cut{ncols},ListDiamCols{ncols+1},cutFeasible]=OptimAsCutsMSColsRec...
(b(ncols),h(ncols),0,0,fcu(ncols),fy,nb3Cols(ncols,:),db3,loadConditions(:,:,ncols+1),...
distrRebarCols{ncols},sepMax,pmin,pmax);

cutColHistory(ncols)=cutFeasible;

nb(ncols+1)=nb3Cols(ncols+1,1)+2*nb3Cols(ncols+1,2)+2*nb3Cols(ncols+1,3);

%% Final column
% Constructability metric of the system, considering cuts

bpxy=b(ncols)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
nbmaxY=(bpxy+sepMin)/(sepMin+dbmin);
nbmaxX=(bpxy+sepMin)/(sepMin+dbmin);
[CSMultiCols(ncols),CS1,CS2]=CSRebarMultiColsRec3DSym(db3,min(rebarAvailable(:,2)),...
    nb3Cols(ncols,:),nb3Cols(ncols+1,:),nbmaxX,nbmaxY,WND,WNB,WDS,WNC);

%% Rebar usage, considering cuts

Hcol=HCols(ncols);

WsCols(1,ncols)=WeightRebarMFColsRec(nb3Cols(ncols,:),nb3Cols(ncols+1,:),db3,ws,Hcol,fcu(ncols));

% Construction cost, considering constructability with cuts
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);
	
CostRebarCols(1,ncols)=UCost*WsCols(1,ncols);

RebarLowCol2Cut{ncols+1}=zeros(size(ListDiamCols{ncols+1},1),1);

%% Overall constructability & Cost

[CSMultiCols(ncols+1),CS1,CS2]=CSRebarMultiColsRec3DSymN(b,h,db3,nb3Cols,min(rebarAvailable(:,2)),sepMin,Cc,...
                                           WND,WNB,WDS,WNC);

% Construction cost, considering constructability with cuts
UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);
CostRebarCols(1,ncols+1)=UCost*sum(WsCols);


end