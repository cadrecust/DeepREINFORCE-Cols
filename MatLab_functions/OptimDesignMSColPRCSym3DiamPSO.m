function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestSeqCostRebarCols,bestcxy,bestMr,bestPr,bestEff,bestDiagram,bestDistrRebar,...
      bestlistDiamRebar,bestRebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamPSO(b,...
      h,fcu,Ccx,Ccy,fy,rebarAvailable,loadConditions,pmin,pmax,HCols,ws,...
      ucfactors,Convplt,secs2Plt,nfigs)
%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=80;
numberOfDimensionSpace=5;
niter=100;

%% Optimization variables 
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
hpxy=max(h)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(hpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

xmax=[ndiam,ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,1,0,0];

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
nbCols=zeros(ncols+1,3,numberOfParticles);
CostRebarCols=zeros(numberOfParticles,3);
for iter=1:niter
    
    % Determine the best position and best performance
    for i=1:numberOfParticles
        position=PositionMatrix(i,:);
        db1=rebarAvailable(position(1),2);
        db2=rebarAvailable(position(2),2);
        db3=rebarAvailable(position(3),2);
        nb2=position(4);
        nb3=position(5);
        dbc(i,:)=[db1,db2,db3];
        
        nbc=[4,nb2,nb3];
        [sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(i,:)),20);
        
        %% Objective function
        [EffCols(i,:),MrCols(i,:),PrCols(i,:),CSMultiCol(i,:),AsCol(i,:),distRebarCols(i,:),...
        ListDiamCols(i,:),RebarLowCol2Cut(i,:),WsCols(i,:),CostRebarCols(i,:),...
        SeqCostRebarCols(:,:,i),DiagramCols(i,:),NeutrAxCols(i,:),nbCols(:,:,i),...
        cutHistCols(i,:),constr(i)]=MSColPRCRecSym3Diam(b,h,Cc,nbc,dbc(i,:),...
        HCols,ws,fy,fcu,loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,...
        pmin,pmax);
        
        cost=CostRebarCols(i,:);
%        performance(i,1)=cost(1,1);
        performance(i,1)=sum(WsCols(i,:));
    end
    for i=1:numberOfParticles
        %% Constraints
        if all([performance(i,1)<bestPerformance, constr(i)==0])
            
            bestPerformance=performance(i,1);
            bestPosition=PositionMatrix(i,:);
            bestWeight=WsCols(i,:);
            bestdbc=dbc(i,:);
            bestnb3=nbCols(:,:,i);
            bestDiagram=DiagramCols(i,:);
            bestcxy=NeutrAxCols(i,:);
            bestEff=EffCols(i,:);
            bestMr=MrCols(i,:);
            bestPr=PrCols(i,:);
            bestCS=CSMultiCol(i,1);
            bestAs=AsCol(i,:);
            bestRebarLowCol2Cut=RebarLowCol2Cut(i,:);
            bestlistDiamRebar=ListDiamCols(i,:);
            bestDistrRebar=distRebarCols(i,:);
            bestCostRebar=CostRebarCols(i,:);
            bestSeqCostRebarCols=SeqCostRebarCols(:,:,i);
            bestCutHist=cutHistCols(i,:);
            feasibleSolution=true;
        end
        
        if all([performance(i)<bestPerformanceSwarm(i),...
                constr(i)==0])
            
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
    legend('Multi-story Column')
    xlabel('Iteration')
    ylabel('Rebar weight (Kg)')
    title({'Optimum convergence of reinforcement',...
            ' Multi-story concrete column'})
    hold on
end

if feasibleSolution==0
    bestPerformance=1e15;
    bestWeight=zeros(1,ncols);
    bestdbc=zeros(1,3);
    bestnb3=zeros(ncols+1,3);
    bestDiagram=cell(1,ncols+1);
    bestcxy=zeros(1,ncols+1);
    bestEff=zeros(1,ncols+1);
    bestMr=zeros(1,ncols+1);
    bestPr=zeros(1,ncols+1);
    bestCS=zeros(1,1);
    bestAs=zeros(1,ncols+1);
    bestRebarLowCol2Cut=cell(1,ncols+1);
    bestlistDiamRebar=cell(1,ncols+1);
    bestDistrRebar=cell(1,ncols+1);
    bestCostRebar=zeros(1,3);
    bestSeqCostRebarCols=zeros(3,ncols,1);
end

if feasibleSolution && isempty(secs2Plt)==0
    nsecs=length(secs2Plt);
    for i=1:nsecs
        if i>ncols
            idxCol=ncols;
        else
            idxCol=i;
        end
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

        CoordCorners=[0.5*b(idxCol) 0.5*h(idxCol);
                     0.5*b(idxCol) -0.5*h(idxCol);
                     -0.5*b(idxCol) -0.5*h(idxCol);
                     -0.5*b(idxCol) 0.5*h(idxCol)];
        
        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(:,:,i),...
          cell2mat(bestDiagram(1,i)),cell2mat(bestDistrRebar(1,i)),b(idxCol),h(idxCol),...
          cell2mat(bestlistDiamRebar(1,i)),gamma,nfigs(i),sec)
    end
end