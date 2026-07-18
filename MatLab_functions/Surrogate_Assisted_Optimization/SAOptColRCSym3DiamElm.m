function [bestAs,bestWeight,bestdbc,bestnb3,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
isfeasible]=SAOptColRCSym3DiamElm(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,...
loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Ao3Cols,colNo)
            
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
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxColsHK13(dbmin,20);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

%% Optimization process
i=0;
isfeasible=false;
bestAs=inf;
for k=1:ndiam
    for j=1:ndiam
        i=i+1;
        nb1=4;
        db2=rebarAvailable(k,2);
        db3=rebarAvailable(j,2);

        db0=sqrt(Ao3Cols(1,1)/pi);
        db1=assignDbAvailable(rebarAvailable,db0);

        ab1=db1^2*pi/4;
        ab2=db2^2*pi/4;
        ab3=db3^2*pi/4;
        nb2=ceil((Ao3Cols(1,2)/2)/ab2);
        nb3=ceil((Ao3Cols(1,3)/2)/ab3);

        nb=nb1+2*nb2+2*nb3;
        dbc(i,:)=[db1,db2,db3];
        nbc(i,:)=[nb1,nb2,nb3];
        [sepMin(i,1),~]=sepMinMaxColsHK13(max(dbc(i,:)),20);

        %% Objective function
        As(i,1)=4*ab1+2*nb2*ab2+2*nb3*ab3;
        Ws(i,1)=WeightRebarMFColsRecElm(nbc(i,:),dbc(i,:),ws,Hc,fcu,ncols,colNo);
        performance(i,1)=As(i,1);

        [distrRebar{i},barDiamList{i},sephor1(i,1),sepver1(i,1)]=...
            distrRebarSym3Cols(b,h,[Ccx,Ccy],nb,nb2,nb3,db1,db2,db3,dvs);

        [tabEff,iloadmax,maxLoadCondition,maxgamma,diagram{i},...
        rotdispositionRebar,rotSection,NeutrAx(i,1)]=multiDiagAxisColRecSym3Diam...
        (b,h,loadConditions,dbc(i,:),80,fy,fcu,Es,4,nb2,nb3,distrRebar{i});

        Eff(i,1)=tabEff(iloadmax,5);
        Pr(i,1)=tabEff(iloadmax,3);
        Mr(i,1)=tabEff(iloadmax,4);

        %% Constructability metric
        [CS(i,1),CS1,CS2]=CSRebarSingleColsRec3DSym(dbc(i,:),max(rebarAvailable(:,2)),nb2,nb3,...
            nbmaxX,nbmaxY,WND,WNB,WDS,WNC);

        UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                              ucManCutBend,ucLorry,quantLorry,perfManCutBend*CS1,...
                              ucManTyeAssem,perfManTyeAssem*CS2);
                          
        CostRebar(i,1)=UCost*Ws(i,1); 

        if all([performance(i)<bestAs, ...
                b*h*pmin<=As(i,1), ...
                As(i,1)<=b*h*pmax,...
                Eff(i,1)<1, ... 
                sephor1(i,1)>=sepMin(i,1), ...
                sepver1(i,1)>=sepMin(i,1)])

            bestAs=performance(i);
            bestWeight=Ws(i,1);
            bestdbc=dbc(i,:);
            bestnb3=nbc(i,:);
            bestDiagram=diagram{i};
            bestcxy=NeutrAx(i,1);
            bestEff=Eff(i,1);
            bestMr=Mr(i,1);
            bestCS=CS(i,1);
            bestlistDiamRebar=barDiamList{i};
            bestDistrRebar=distrRebar{i};
            sepRebarXY=[sephor1(i,1),sepver1(i,1)];
            bestCostRebar=CostRebar(i,1);

            isfeasible=true;
            break;
        end
    end
end
    
if isfeasible==0
    bestAs=1e10; % rebar volume (mm^3)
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
        if all([rebarAvailable(i+1,2)>=db0,rebarAvailable(i,2)<=db0])
            db=rebarAvailable(i,2);
        end
    end
end