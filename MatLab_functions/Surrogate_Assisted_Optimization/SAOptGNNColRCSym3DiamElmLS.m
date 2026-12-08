function [bestPerformance,bestWeight,bestdbc,bestnb3,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
isfeasible]=SAOptGNNColRCSym3DiamElmLS(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,...
loadConditions,pmin,pmax,ws,ucfactors,Ao3Cols,Convplt,colNo)
            
ncols=length(Hc);
Es=fy/0.00217;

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

%% Optimization variables 
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
hpxy=max(h)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(hpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

%% Optimization process
iterHist=[];
performanceHist=[];
isfeasible=false;
bestPerformance=inf;

maxTrials=5;
nCombos=ndiam^3;
distRebarCols=cell(nCombos,1);
ListDiamCols=cell(nCombos,1);
DiagramCols=cell(nCombos,1);
ComboMatrix=zeros(nCombos,3);
performance=zeros(nCombos,1);
% Double loop for linear search of optimum design
k=0;
for i=1:ndiam
    for j=1:ndiam
        for q=1:ndiam
            k=k+1;
            ComboMatrix(k,:)=[i,j,q];
            position=ComboMatrix(k,:);
            
            nb1=4;
            %db0=sqrt(Ao3Cols(1,1)/pi);
            %db1=assignDbAvailable(rebarAvailable,db0);
            db1=rebarAvailable(position(1),2);
            db2=rebarAvailable(position(2),2);
            db3=rebarAvailable(position(3),2);
            
            ab1=db1^2*pi/4;
            ab2=db2^2*pi/4;
            ab3=db3^2*pi/4;
    
            dbc(k,:)=[db1,db2,db3];
            [sepMin(k,1),sepMax(k,1)]=sepMinMaxColsHK13(max(dbc(k,:)),20);
    
            nbminYCol=max([fix((hpxy+sepMax(k,1))/(sepMax(k,1)+db3)),0]);
            nbminXCol=max([fix((bpxy+sepMax(k,1))/(sepMax(k,1)+db2)),0]);
    
            nb2=max([min([fix(((Ao3Cols(1,2))/2)/ab2)]),nbminXCol]);
            nb3=max([min([fix(((Ao3Cols(1,3))/2)/ab3)]),nbminYCol]);
    
            nb=nb1+2*nb2+2*nb3;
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
                nbmaxX,nbmaxY);
                            
            UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                                  ucManCutBend,ucLorry,quantLorry,perfManCutBend*CS1,...
                                  ucManTyeAssem,perfManTyeAssem*CS2);
            CostRebar(k,1)=UCost*Ws(k,1); 
            
            constrViolationCount = 0;
            if any([As(k,1)<b*h*pmin])
                constrViolationCount = constrViolationCount + 1;
            end
            if any([As(k,1)>b*h*pmax])
                constrViolationCount = constrViolationCount + 1;
            end
            if Eff(k,1)>1
                constrViolationCount = constrViolationCount + 1;
            end
            if any([sephor1(k,1)<sepMin(k,1),sepver1(k,1)<sepMin(k,1)])
                constrViolationCount = constrViolationCount + 1;
            end
            if any([sephor1(k,1)>sepMax(k,1),sepver1(k,1)>sepMax(k,1)])
                constrViolationCount = constrViolationCount + 1;
            end
    
            if all([performance(k)<bestPerformance, ...
                    constrViolationCount==0])
    
                bestPerformance=performance(k);
                bestPosition=ComboMatrix(k,:);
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
            if k==maxTrials
                break;
            end
        end

        if k==maxTrials
            break;
        end
    end

    if k==maxTrials
        break;
    end
end

% Optima Convergence Graph
if Convplt==1 && isfeasible
    figure(4)
    if colNo==1
        plot(iterHist,...
           performanceHist,'-o')
        hold on
        legend('Column 1')
        hold on
    else
        plot(iterHist,...
           performanceHist,'-o','DisplayName',strcat('Column',num2str(colNo)))
        hold on
    end

    xlabel('Iteration')
    ylabel('Rebar cross-section area (mm^2)')
    title({'Optimum convergence of reinforcement - Concrete columns';
            'PSO'})
    hold on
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
        if all([rebarAvailable(i+1,2)>=db0,rebarAvailable(i,2)<=db0])
            db=rebarAvailable(i,2);
        end
    end
end