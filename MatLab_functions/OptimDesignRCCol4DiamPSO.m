function [bestPerformance,bestWeight,bestdbc,bestnb4,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
bestIdxLoad,isfeasible]=OptimDesignRCCol4DiamPSO(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,...
loadConditions,pmin,pmax,ws,ucfactors,WfaConstr,Convplt,colNo)
            
ncols=length(Hc);
WND=WfaConstr(1);
WNB=WfaConstr(2);
WDS=WfaConstr(3);
WNC=WfaConstr(4);

Es=fy/0.00217;

%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=100;
numberOfDimensionSpace=6;
niter=80;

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
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=b-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

xmax=[ndiam,ndiam,ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,1,1,2,0];

maxVelocity=(xmax-xmin)./dt;

%% Generate position and velocity vector of each particle
    
for i=1:numberOfParticles
    for j=1:numberOfDimensionSpace
        r=rand;
        PositionMatrix(i,j)=xmin(j)+fix(r*(xmax(j)-xmin(j)-1));
        velocityMatrix(i,j)=alphaPSO/dt*(-(xmax(j)-xmin(j))*0.5+r*(xmax(j)-xmin(j)));
    end
end

%% Optimization process
iterHist=[];
performanceHist=[];
isfeasible=false;
bestPerformance=inf;

bestPosition=zeros(1,numberOfDimensionSpace);
bestPositionSwarmMatrix=PositionMatrix;
bestPerformanceSwarm=inf(numberOfParticles,1);
for iter=1:niter
    
    % Determine the best position and best performance
    parfor i=1:numberOfParticles
        position=PositionMatrix(i,:);
        db1=rebarAvailable(position(1),2);
        db2=rebarAvailable(position(2),2);
        db3=rebarAvailable(position(3),2);
        db4=rebarAvailable(position(4),2);
        nb1=position(5);
        nb2=nb1;
        nb3=position(6);
        nb4=nb3;
        dbc(i,:)=[db1,db2,db3,db4];
        
        ab1=db1.^2*pi/4;
        ab2=db2.^2*pi/4;
        ab3=db3.^2*pi/4;
        ab4=db4.^2*pi/4;
        
        nb=nb1+nb2+nb3+nb4;
        dbc(i,:)=[db1,db2,db3,db4];
        nbc(i,:)=[nb1,nb2,nb3,nb4];
        isNbFeasible(i,1)=nb4ConstraintDiamReCols(nbc(i,:));
        
        [sepMin(i,1),sepMax(i,1)]=sepMinMaxColsHK13(max(dbc(i,:)),20);
        
        %% Objective function
        As(i,1)=nb1*ab1+nb2*ab2+nb3*ab3+nb4*ab4;
        Ws(i,1)=WeightRebarMFColsRecElm4D(nbc(i,:),dbc(i,:),ws,Hc,fcu,ncols,colNo);
        performance(i,1)=As(i,1);
        
        [distrRebar{i},barDiamList{i},sephor1(i,1),sephor2(i,1),sepver1(i,1),...
         sepver2(i,1),sepMaxHor(i,1),sepMaxVer(i,1)]=distrRebarAsym4Cols...
         (b,h,[Ccx,Ccy],nb1,nb2,nb3,nb4,db1,db2,db3,db4,dvs);
        
        [tabEff,iloadmax,maxLoadCondition,maxgamma,diagram{i},...
        rotdispositionRebar,rotSection,NeutrAx(i,1)]=multiDiagAxisColRecAsym4Diam...
        (b,h,loadConditions,dbc(i,:),80,fy,fcu,Es,nb1,nb2,nb3,nb4,distrRebar{i});
        
        idxMaxLoad(i,1)=iloadmax;
        Eff(i,1)=tabEff(iloadmax,5);
        Pr(i,1)=tabEff(iloadmax,3);
        Mr(i,1)=tabEff(iloadmax,4);
        
        %% Constructability metric
        bpxy=b-2*Ccx-2*dvs-2*sepMin(i,1)-2*dbmin;
        nbmaxY=(bpxy+sepMin(i,1))/(sepMin(i,1)+dbmin);
        nbmaxX=(bpxy+sepMin(i,1))/(sepMin(i,1)+dbmin);

        [CS(i,1),CS1,CS2]=CSRebarSingleColsRec4Diam(dbc(i,:),12,...
            nb1,nb2,nb3,nb4,nbmaxX,nbmaxY,WND,WNB,WDS,WNC);
        
        UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                              ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                              ucManTyeAssem,perfManTyeAssem/CS2);
        CostRebar(i,1)=UCost*Ws(i,1); 
    end
    for i=1:numberOfParticles
        if all([performance(i)<bestPerformance, ...
                b*h*pmin<=As(i,1), ...
                As(i,1)<=b*h*pmax,...
                Eff(i,1)<1, ... 
                sephor1(i,1)>=sepMin(i,1), ...
                sepver1(i,1)>=sepMin(i,1), ...
                sephor2(i,1)>=sepMin(i,1), ...
                sepver2(i,1)>=sepMin(i,1),...
                sepMaxHor(i,1) <= sepMax(i,1),...
                sepMaxVer(i,1) <= sepMax(i,1),...
                isNbFeasible(i,1)])
            
            bestPerformance=performance(i);
            bestPosition=PositionMatrix(i,:);
            bestWeight=Ws(i,1);
            bestdbc=dbc(i,:);
            bestnb4=nbc(i,:);
            bestDiagram=diagram{i};
            bestcxy=NeutrAx(i,1);
            bestEff=Eff(i,1);
            bestMr=Mr(i,1);
            bestCS=CS(i,1);
            bestIdxLoad=idxMaxLoad(i,1);
            bestlistDiamRebar=barDiamList{i};
            bestDistrRebar=distrRebar{i};
            sepRebarXY=[sephor1(i,1),sepver1(i,1)];
            bestCostRebar=CostRebar(i,1);
            
            isfeasible=true;
        end
        
        if all([performance(i)<bestPerformanceSwarm(i),...
                b*h*pmin<=As(i,1), ...
                As(i,1)<=b*h*pmax,...
                Eff(i,1)<1, ... 
                sephor1(i,1)>=sepMin(i,1), ...
                sepver1(i,1)>=sepMin(i,1), ...
                sephor2(i,1)>=sepMin(i,1), ...
                sepver2(i,1)>=sepMin(i,1),...
                sepMaxHor(i,1) <= sepMax(i,1),...
                sepMaxVer(i,1) <= sepMax(i,1),...
                isNbFeasible(i,1)])
            
            bestPerformanceSwarm(i)=performance(i);
            bestPositionSwarmMatrix(i,:)=PositionMatrix(i,:);
        end
    end
    iterHist=[iterHist,iter];
    performanceHist=[performanceHist,bestPerformance];
    
    %% Global best position 
    globalBestPosition=bestPosition;
    globalBestPerformance=bestPerformance;
    
    %% Velocity and position uptdating 
    
    for i=1:numberOfParticles
        q=rand;
        r=rand;
        
        % Velocity updating
        for j=1:numberOfDimensionSpace
            velocityMatrix(i,j)=inertiaWeight*velocityMatrix(i,j)+...
                c1*q*((bestPositionSwarmMatrix(i,j)-PositionMatrix(i,j))/dt)+...
                c2*r*((bestPosition(j)-PositionMatrix(i,j)));
        end
        absolouteValueVelocity=abs(velocityMatrix(i,:));
        valueVelocity=velocityMatrix(i,:);
        
        for j=1:numberOfDimensionSpace
            if (absolouteValueVelocity(j)>maxVelocity(j))
                    velocityMatrix(i,j)=maxVelocity(j);
            end
            if (valueVelocity(j)<-maxVelocity(j))
                    velocityMatrix(i,j)=-maxVelocity(j);
            end
        end

        % position uptdating
        for j=1:numberOfDimensionSpace
            newPosition=fix(PositionMatrix(i,j)+...
                                velocityMatrix(i,j)*dt);
            if newPosition<xmin(j)
                newPosition=xmin(j);
            elseif newPosition>xmax(j)
                newPosition=xmax(j);
            end
            PositionMatrix(i,j)=fix(newPosition);
        end
    end
    if(inertiaWeight*betaPSO<0.3)
        inertiaWeight=inertiaWeight;
    else
        inertiaWeight=inertiaWeight*betaPSO;
    end

end

% Optima Convergence Graph
if Convplt==1 && isfeasible
    figure(1)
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
    ylabel('Rebar weight (Kgf)')
    title({'Optimum convergence of reinforcement - Concrete columns';
            'PSO'})
    hold on
end

if isfeasible==0
    bestPerformance=1e10; % rebar volume (mm^3)
    bestWeight=0;
    bestdbc=zeros(1,4);
    bestnb4=zeros(1,4);
    bestDiagram=[];
    bestcxy=0;
    bestEff=0;
    bestMr=0;
    bestCS=0;
    bestIdxLoad=0;
    bestlistDiamRebar=[];
    bestDistrRebar=[];
    sepRebarXY=0;
    bestCostRebar=0;
    
    disp('No rebar solution was found for this column')
end
