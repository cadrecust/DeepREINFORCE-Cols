function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb4,bestCS,bestCostRebar,...
      bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
      bestRebarLowCol2Cut]=OptimDesignMSColPRCAsym4DiamPSO(b,h,fcu,Ccx,Ccy,...
      fy,rebarAvailable,loadConditions,pmin,pmax,HCols,ws,ucfactors,WfaConstr,...
      Convplt,secs2Plt,nfigs)
%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=80;
numberOfDimensionSpace=6;
niter=60;

%% Optimization variables 
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

xmax=[ndiam,ndiam,ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,1,1,2,0];

maxVelocity=(xmax-xmin)./dt;

%% Generate position and velocity vector of each particle
    
parfor i=1:numberOfParticles
    for j=1:numberOfDimensionSpace
        r=rand;
        PositionMatrix(i,j)=xmin(j)+fix(r*(xmax(j)-xmin(j)-1));
        velocityMatrix(i,j)=alphaPSO/dt*(-(xmax(j)-xmin(j))*0.5+r*(xmax(j)-xmin(j)));
    end
end

%% Optimization process
ncols=max(size(b));
iterHist=[];
performanceHist=[];
feasibleSolution=false;
bestPerformance=inf;

Cc=[Ccx,Ccy];
bestPosition=zeros(1,numberOfDimensionSpace);
bestPositionSwarmMatrix=PositionMatrix;
bestPerformanceSwarm=inf(numberOfParticles,1);

distRebarCols=cell(numberOfParticles,ncols+1);
ListDiamCols=cell(numberOfParticles,ncols+1);
RebarLowCol2Cut=cell(numberOfParticles,ncols+1);
DiagramCols=cell(numberOfParticles,ncols+1);
nbCols=zeros(ncols+1,4,numberOfParticles);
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
        
        nbc=[nb1,nb2,nb3,nb4];
        [sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(i,:)),20);
        
        %% Objective function
        [idxMaxLoadCols(i,:),EffCols(i,:),MrCols(i,:),CSMultiCol(i,:),AsCol(i,:),distRebarCols(i,:),...
        ListDiamCols(i,:),RebarLowCol2Cut(i,:),WsCols(i,:),CostRebarCols(i,:),...
        DiagramCols(i,:),NeutrAxCols(i,:),nbCols(:,:,i),cutHistCols(i,:),...
        constr(i)]=MSColPRCRecAsym4Diam(b,h,Cc,nbc,dbc(i,:),HCols,ws,fy,fcu,...
        loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,pmin,pmax,WfaConstr);
        
        performance(i)=sum(WsCols(i,:));
        
        CSMultiColk=CSMultiCol(i,:);
    end
    for i=1:numberOfParticles
        %% Constraints
        if all([performance(i)<bestPerformance, constr(i)==0])
            
            bestPerformance=performance(i);
            bestPosition=PositionMatrix(i,:);
            bestWeight=WsCols(i,:);
            bestdbc=dbc(i,:);
            bestnb4=nbCols(:,:,i);
            bestDiagram=DiagramCols(i,:);
            bestcxy=NeutrAxCols(i,:);
            bestEff=EffCols(i,:);
            bestMr=MrCols(i,:);
            bestCS=CSMultiCol(i,:);
            bestAs=AsCol(i,:);
            bestRebarLowCol2Cut=RebarLowCol2Cut(i,:);
            bestlistDiamRebar=ListDiamCols(i,:);
            bestDistrRebar=distRebarCols(i,:);
            bestCostRebar=CostRebarCols(i,:);
            bestCutHist=cutHistCols(i,:);
            bestIdxMaxLoadCols=idxMaxLoadCols(i,:);
            feasibleSolution=true;
        end
        
        if all([performance(i)<bestPerformanceSwarm(i),...
                constr==0])
            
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
if Convplt==1 && feasibleSolution
    figure(1)
    plot(iterHist,...
       performanceHist,'-o')
    hold on
    legend('Multi-floor Column')
    xlabel('Iteration')
    ylabel('Rebar weight (Kg)')
    title({'Optimum convergence of reinforcement',...
            ' Multi-story concrete column'})
    hold on
end

if feasibleSolution==0
    bestPerformance=1e15;
    bestWeight=zeros(1,ncols);
    bestdbc=zeros(1,4);
    bestnb4=zeros(ncols+1,4);
    bestDiagram=cell(1,ncols+1);
    bestcxy=zeros(1,ncols+1);
    bestEff=zeros(1,ncols+1);
    bestMr=zeros(1,ncols+1);
    bestCS=zeros(1,ncols+1);
    bestAs=zeros(1,ncols+1);
    bestRebarLowCol2Cut=cell(1,ncols+1);
    bestlistDiamRebar=cell(1,ncols+1);
    bestDistrRebar=cell(1,ncols+1);
    bestCostRebar=zeros(1,ncols+1);
    bestIdxMaxLoadCols=zeros(1,ncols+1);
    disp('No feasible rebar design solution was found for this column.')
end

if feasibleSolution && isempty(secs2Plt)==0
    nsecs=length(secs2Plt);
    for j=1:nsecs
        if j>ncols
            i=ncols;
        else
            i=j;
        end
        sec=secs2Plt(i);
        CoordCorners=[0.5*b(i) 0.5*h(i);
                      0.5*b(i) -0.5*h(i);
                     -0.5*b(i) -0.5*h(i);
                     -0.5*b(i) 0.5*h(i)];
        
        Pu=loadConditions(bestIdxMaxLoadCols(i),2,sec);
        Mux=loadConditions(bestIdxMaxLoadCols(i),3,sec);
        Muy=loadConditions(bestIdxMaxLoadCols(i),4,sec);
        alpha=rad2deg(atan(Mux/Muy));
        if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
            Maxgamma=(90-alpha)+180;
        elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
            Maxgamma=90-alpha; % This is the angle for the section to be rotated at
                            % so that the resultant moment of Mx and My is now Mx'
        end
        Mxy=sqrt(Mux^2+Muy^2);
        transMaxLoadCondition=[1 Pu Mxy];

        PlotUniAxRecSecRebarCols(CoordCorners,transMaxLoadCondition,...
          cell2mat(bestDiagram(1,j)),cell2mat(bestDistrRebar(1,j)),b(i),...
          h(i),cell2mat(bestlistDiamRebar(1,j)),Maxgamma,nfigs(j),sec)
    end
end