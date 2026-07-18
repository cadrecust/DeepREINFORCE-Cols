function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
      bestRebarCol2Cut]=SAOptimMSColPRC3DSymPSO(b,h,fcu,Ccx,Ccy,fy,...
      rebarAvailable,loadConditions,pmin,pmax,HCols,ws,ucfactors,WfaConstr,...
      Ao3Cols,Convplt,secs2Plt,nfigs)
%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=15;
numberOfDimensionSpace=2;
niter=20;

%% Optimization variables 
ndiam=size(rebarAvailable,1);
xmax=[ndiam,ndiam];
xmin=[1,1];

maxVelocity=(xmax-xmin)./dt;

%% Generate position and velocity vector of each particle
PositionMatrix=zeros(numberOfParticles,numberOfDimensionSpace);
velocityMatrix=zeros(numberOfParticles,numberOfDimensionSpace);
parfor i=1:numberOfParticles
    for j=1:numberOfDimensionSpace
        r=rand;
        PositionMatrix(i,j)=xmin(j)+fix(r*(xmax(j)-xmin(j)-1));
        velocityMatrix(i,j)=alphaPSO/dt*(-(xmax(j)-xmin(j))*0.5+r*(xmax(j)-xmin(j)));
    end
end

%% Optimization process
ncols=size(b,2);
iterHist=[];
performanceHist=[];
feasibleSolution=false;
bestPerformance=inf;

Cc=[Ccx,Ccy];
bestPosition=zeros(1,numberOfDimensionSpace);
bestPositionSwarmMatrix=PositionMatrix;
bestPerformanceSwarm=inf(numberOfParticles,1);
performance=zeros(numberOfParticles,1);
distRebarCols=cell(numberOfParticles,ncols+1);
ListDiamCols=cell(numberOfParticles,ncols+1);
DiagramCols=cell(numberOfParticles,ncols+1);
RebarCol2Cut=cell(numberOfParticles,ncols+1);
nbCols=zeros(ncols+1,3,numberOfParticles);
for iter=1:niter
    % Determine the best position and best performance
    parfor i=1:numberOfParticles
        position=PositionMatrix(i,:);
        
        nb1=4;
        %db1=rebarAvailable(position(1),2);
        db2=rebarAvailable(position(1),2);
        db3=rebarAvailable(position(2),2);
        
        db0=sqrt(Ao3Cols(1,1)/pi);
        db1=assignDbAvailable(rebarAvailable,db0);
        
        ab2=db2^2*pi/4;
        ab3=db3^2*pi/4;
        nb2=ceil((Ao3Cols(1,2)/2)/ab2);
        nb3=ceil((Ao3Cols(1,3)/2)/ab3);
        dbc(i,:)=[db1,db2,db3];
        
        nbc(i,:)=[nb1,nb2,nb3];
        [sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(i,:)),20);
        
        %% Objective function
        [EffCols(i,:),MrCols(i,:),CSMultiCol(i,:),AsCol(i,:),distRebarCols(i,:),...
        ListDiamCols(i,:),RebarCol2Cut(i,:),WsCols(i,:),CostRebarCols(i,:),...
        DiagramCols(i,:),NeutrAxCols(i,:),nbCols(:,:,i),cutHistCols(i,:),constr(i,1)]=...
        OptimMultiColRecSym3Diam(b,h,Cc,nbc(i,:),dbc(i,:),HCols,ws,fy,fcu,...
        loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,pmin,pmax,WfaConstr);
        
        performance(i,1)=sum(WsCols(i,:));
    end

    for i=1:numberOfParticles
        %% Constraints
        if all([performance(i,1)<bestPerformance, ...
                constr(i,1)==0])
            
            bestPerformance=performance(i);
            bestPosition=PositionMatrix(i,:);
            bestWeight=WsCols(i,:);
            bestdbc=dbc(i,:);
            bestnb3=nbCols(:,:,i);
            bestDiagram=DiagramCols(i,:);
            bestcxy=NeutrAxCols(i,:);
            bestEff=EffCols(i,:);
            bestMr=MrCols(i,:);
            bestCS=CSMultiCol(i,:);
            bestAs=AsCol(i,:);
            bestlistDiamRebar=ListDiamCols(i,:);
            bestDistrRebar=distRebarCols(i,:);
            bestRebarCol2Cut=RebarCol2Cut(i,:);
            bestCostRebar=CostRebarCols(i,:);
            bestCutHist=cutHistCols(i,:);
            feasibleSolution=true;
        end
        
        if all([performance(i,1)<bestPerformanceSwarm(i,1),...
                constr(i,1)==0])
            
            bestPerformanceSwarm(i,1)=performance(i,1);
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
            ' Multi-floor concrete column'})
    hold on
end

if feasibleSolution==0
    bestPerformance=1e15;
    bestWeight=zeros(1,3);
    bestdbc=zeros(1,3);
    bestnb3=zeros(ncols+1,3);
    bestDiagram=cell(1,3);
    bestcxy=0;
    bestEff=0;
    bestMr=0;
    bestCS=0;
    bestAs=0;
    bestlistDiamRebar=cell(1,3);
    bestDistrRebar=cell(1,3);
    bestRebarCol2Cut=cell(1,3);
    bestCostRebar=0;
            
end

if feasibleSolution && isempty(secs2Plt)==0
    nsecs=length(secs2Plt);
    for i=1:nsecs
        sec=secs2Plt(i);
        Mux=loadConditions(1,3,sec);
        Muy=loadConditions(1,4,sec);
        alpha=rad2deg(atan(Mux/Muy));
        if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
            gamma=(90-alpha)+180;
        elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
            gamma=90-alpha; % This is the angle for the section to be rotated at
                            % so that the resultant moment of Mx and My is now Mx'
        end

        CoordCorners=[0.5*b(i) 0.5*h(i);
                     0.5*b(i) -0.5*h(i);
                     -0.5*b(i) -0.5*h(i);
                     -0.5*b(i) 0.5*h(i)];

        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(:,:,i),...
          cell2mat(bestDiagram(1,i)),cell2mat(bestDistrRebar(1,i)),b(i),h(i),...
          cell2mat(bestlistDiamRebar(1,i)),gamma,nfigs(i),sec)
    end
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