function [optAs,nbnew4,idxMaxLoad,EffOpt,PrOpt,MrOpt,OptDiagram,OptNA,...
    OptDistrRebarNew,OptRebarLowCol2Cut,OptBarDiamListNew,cutFeasible]=...
    OptimAsCutsMSColsRecAsym4DPSO(bUpperCol,hUpperCol,dbcol,dhcol,...
    fcuUpperCol,fy,nb4LowCol,db4,loadsUpCol,distrRebarLowCol,sepMax,pmin,pmax)

sfacB=bUpperCol/(bUpperCol+dbcol);
sfacH=hUpperCol/(hUpperCol+dhcol);
distrRebarLowCol(:,1)=distrRebarLowCol(:,1)*sfacB;
distrRebarLowCol(:,2)=distrRebarLowCol(:,2)*sfacH;

Es=fy/0.00217;
Amin=pmin*bUpperCol*hUpperCol;
Amax=pmax*bUpperCol*hUpperCol;

AsLowCol=nb4LowCol(1)*db4(1).^2*pi/4+...
         nb4LowCol(2)*db4(2).^2*pi/4+...
         nb4LowCol(3)*db4(3).^2*pi/4+...
         nb4LowCol(4)*db4(4).^2*pi/4;
bestPerformance=AsLowCol;

nbLowCol1=nb4LowCol(1);
nbLowCol2=nb4LowCol(2);
nbLowCol3=nb4LowCol(3);
nbLowCol4=nb4LowCol(4);

if mod(nbLowCol1,2)==0
    ctb1=2;
else
    ctb1=1;
end
if mod(nbLowCol2,2)==0
    ctb2=2;
else
    ctb2=1;
end
if mod(nbLowCol3,2)==0
    clr1=2;
else
    clr1=1;
end
if mod(nbLowCol4,2)==0
    clr2=2;
else
    clr2=1;
end
cutFeasible=false;

%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=30;
numberOfDimensionSpace=4;
niter=25;

%% Optimization variables 

xmax=[nbLowCol1-2,nbLowCol2-2,nbLowCol3,nbLowCol4];
xmin=[0,0,0,0];

maxVelocity=(xmax-xmin)./dt;
%% Generate position and velocity vector of each particle
    
for i=1:numberOfParticles
    for j=1:numberOfDimensionSpace
        r=rand;
        PositionMatrix(i,j)=xmin(j)+fix(r*(xmax(j)-xmin(j)-1));
        velocityMatrix(i,j)=alphaPSO/dt*(-(xmax(j)-xmin(j))*0.5+r*(xmax(j)-xmin(j)));
    end
end

iterHist=[];
performanceHist=[];
bestPosition=zeros(1,numberOfDimensionSpace);
performance=zeros(numberOfParticles,1);
bestPositionSwarmMatrix=PositionMatrix;
bestPerformanceSwarm=inf(numberOfParticles,1);
for iter=1:niter
    
    % Determine the best position and best performance
    for i=1:numberOfParticles
        position=PositionMatrix(i,:);
        nbT2Cut=position(1);
        nbB2Cut=position(2);
        nbL2Cut=position(3);
        nbR2Cut=position(4);
        
        [isFeasibleUNB]=distrConstrCutAsym4D(nbT2Cut,nbB2Cut,nbL2Cut,nbR2Cut,...
                                             ctb1,ctb2,clr1,clr2);
        if isFeasibleUNB
            nb4Col=[nbLowCol1-nbT2Cut,...
                    nbLowCol2-nbB2Cut,...
                    nbLowCol3-nbL2Cut,...
                    nbLowCol4-nbR2Cut];

            nb1new=nb4Col(1);
            nb2new=nb4Col(2);
            nb3new=nb4Col(3);
            nb4new=nb4Col(4);

            [rebarLowCol2Cut,distrRebarNew,barDiamListNew,sepRebarT,...
             sepRebarB,sepRebarL,sepRebarR]=redistRebarColAsym4Diam...
             (distrRebarLowCol,nbLowCol1,nbLowCol2,nbLowCol3,nbLowCol4,...
             db4,nbT2Cut,nbB2Cut,nbL2Cut,nbR2Cut);

            performance(i)=nb4Col(1)*db4(1).^2*pi/4+...
                nb4Col(2)*db4(2).^2*pi/4+...
                nb4Col(3)*db4(3).^2*pi/4+...
                nb4Col(4)*db4(4).^2*pi/4;

            [tabEff,iloadmax,maxLoadCondition,maxgamma,diagram,...
            rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecAsym4Diam...
            (bUpperCol,hUpperCol,loadsUpCol,db4,80,fy,fcuUpperCol,Es,nb1new,...
            nb2new,nb3new,nb4new,distrRebarNew);

            Eff=tabEff(iloadmax,5);
            Pr=tabEff(iloadmax,3);
            Mr=tabEff(iloadmax,4);
        else
            performance(i)=1e4;
            Eff=0;
            iloadmax=0;
            Pr=0;
            Mr=0;
            diagram=[];
            NeutrAx=0;
            nb4Col=zeros(1,4);
            distrRebarNew=[];
            barDiamListNew=[];
            rebarLowCol2Cut=[];
            sepRebarT=1e3;
            sepRebarB=1e3;
            sepRebarL=1e3;
            sepRebarR=1e3;
        end
        if all([performance(i)<bestPerformance,sepRebarR<=sepMax,...
                sepRebarT<=sepMax,sepRebarB,sepRebarL<=sepMax,...
                performance(i)>=Amin,performance(i)<=Amax,Eff<1,...
                isFeasibleUNB]) 
            bestPerformance=performance(i);
            EffOpt=Eff;
            idxMaxLoad=iloadmax;
            PrOpt=Pr;
            MrOpt=Mr;
            OptDiagram=diagram;
            OptNA=NeutrAx;
            nbnew4=nb4Col;
            OptDistrRebarNew=distrRebarNew;
            OptBarDiamListNew=barDiamListNew;
            OptRebarLowCol2Cut=rebarLowCol2Cut;
            cutFeasible=true;
        end
        if all([performance(i)<bestPerformance,sepRebarR<=sepMax,...
                sepRebarT<=sepMax,sepRebarB,sepRebarL<=sepMax,...
                performance(i)>=Amin,performance(i)<=Amax,Eff<1,isFeasibleUNB]) 
            
            bestPerformanceSwarm(i)=performance(i);
            bestPositionSwarmMatrix(i,:)=position;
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

if cutFeasible==0 % when no cut is feasible, then the original design is
                  % considered
    nbnew4=nb4LowCol;
    nb1new=nbnew4(1);
    nb2new=nbnew4(2);
    nb3new=nbnew4(3);
    nb4new=nbnew4(4);
    
    OptDistrRebarNew=distrRebarLowCol;
    OptRebarLowCol2Cut=zeros(size(distrRebarLowCol,1),1);
    OptBarDiamListNew=[repmat(db4(1),nb1new,1);
                       repmat(db4(2),nb2new,1);
                       repmat(db4(3),nb3new,1);
                       repmat(db4(4),nb4new,1)];
    
    [tabEff,iloadmax,maxLoadCondition,maxgamma,OptDiagram,...
    rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecAsym4Diam...
    (bUpperCol,hUpperCol,loadsUpCol,db4,80,fy,fcuUpperCol,Es,nb1new,...
    nb2new,nb3new,nb4new,OptDistrRebarNew);
    
    Eff=tabEff(iloadmax,5);
    Pr=tabEff(iloadmax,3);
    Mr=tabEff(iloadmax,4);

    optAs=AsLowCol;
    EffOpt=Eff;
    PrOpt=Pr;
    MrOpt=Mr;
    OptNA=NeutrAx;
    idxMaxLoad=iloadmax;
else
    optAs=bestPerformance;
end
end
function [isFeasible]=distrConstrCutAsym4D(nbcut1,nbcut2,nbcut3,nbcut4,...
                                            ctb1,ctb2,clr1,clr2)
    
    if mod(nbcut1,ctb1)>0
        isFeasible1=false;
    else
        isFeasible1=true;

    end
    if mod(nbcut2,ctb2)>0
        isFeasible2=false;
    else
        isFeasible2=true;
    end
    if mod(nbcut3,clr1)>0
        isFeasible3=false;
    else
        isFeasible3=true;

    end
    if mod(nbcut4,clr2)>0
        isFeasible4=false;
    else
        isFeasible4=true;

    end

    if all([isFeasible1,isFeasible2,isFeasible3,isFeasible4])
        isFeasible=true;
    else
        isFeasible=false;
    end
end