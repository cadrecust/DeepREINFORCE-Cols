function [bestPerformance,bestWeight,bestdbc,bestnb3,bestCS,bestCostRebar,...
sepRebarXY,bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
isfeasible]=OptimDesignRCColSym3DiamPSO(b,h,Hc,fcu,Ccx,Ccy,fy,rebarAvailable,...
loadConditions,pmin,pmax,ws,ucfactors,ConvpltPSO,colNo)
            
ncols=length(Hc);

Es=fy/0.00217;

%% PSO algorithmic parameters 
alphaPSO=1;
c1=2; % cognitive component
c2=2; % social component
dt=0.5;
inertiaWeight=1.3;
betaPSO=0.99;

numberOfParticles=80;
niter=100;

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
hpxy=h-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(hpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

xmax=[ndiam,ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,1,0,0];
%{
xmax=[ndiam,ndiam,nbmaxX,nbmaxY];
xmin=[1,1,0,0];
%}
%{
xmax=[ndiam,nbmaxX,nbmaxY];
xmin=[1,0,0];
%}
maxVelocity=(xmax-xmin)./dt;

numberOfDimensionSpace=length(xmax);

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
    for i=1:numberOfParticles
        position=PositionMatrix(i,:);
		%{
        db1=rebarAvailable(position(1),2);
        db2=db1;
        db3=db1;
        nb1=4;
        nb2=position(2);
        nb3=position(3);
        %}
        db1=rebarAvailable(position(1),2);
        db2=rebarAvailable(position(2),2);
        db3=rebarAvailable(position(3),2);
        nb1=4;
        nb2=position(4);
        nb3=position(5);

        ab1=db1.^2*pi/4;
        ab2=db2.^2*pi/4;
        ab3=db3.^2*pi/4;
        
        nb=nb1+2*nb2+2*nb3;
        dbc(i,:)=[db1,db2,db3];
        nbc(i,:)=[nb1,nb2,nb3];

        nDiams(i,1) = difDiamSizesLayers(dbc(i,:));
        [sepMin(i,1),sepMax(i,1)]=sepMinMaxColsHK13(max(dbc(i,:)),20);
        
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
        bpxy=b-2*Ccx-2*dvs-2*sepMin(i,1)-2*dbmin;
        nbmaxY=(bpxy+sepMin(i,1))/(sepMin(i,1)+dbmin);
        nbmaxX=(bpxy+sepMin(i,1))/(sepMin(i,1)+dbmin);

        [CS(i,1),CS1,CS2]=CSRebarSingleColsRec3DSym(dbc(i,:),12,...
            nb2,nb3,nbmaxX,nbmaxY);
                        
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
                sepver1(i,1)>=sepMin(i,1),... 
                nDiams(i,1)>0])
            
            bestPerformance=performance(i);
            bestPosition=PositionMatrix(i,:);
            bestWeight=Ws(i,1);
            bestdbc=dbc(i,:);
            bestnb3=nbc(i,:);
            bestDiagram=diagram{i};
            bestcxy=NeutrAx(i,1);
            bestEff=Eff(i,1);
            bestMr=Mr(i,1);
			bestPr=Pr(i,1);
            bestCS=CS(i,1);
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
                sepver1(i,1)>=sepMin(i,1),... 
                nDiams(i,1)>0])
            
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
bestEff
            bestMr
			bestPr
% Optima Convergence Graph
if all([ConvpltPSO==1,isfeasible])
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
    bestdbc=zeros(1,3);
    bestnb3=zeros(1,3);
    bestDiagram=[];
    bestcxy=0;
    bestEff=0;
    bestMr=0;
    bestCS=0;
    bestlistDiamRebar=[];
    bestDistrRebar=[];
    sepRebarXY=zeros(1,2);
    bestCostRebar=0;
    bestRotSec=[];
    bestRotRebar=[];
end
end

function nDiams = difDiamSizesLayers(vector)
    nitemsVec=length(vector);
    dbsecdif0=[];
    for ii=1:nitemsVec
        dbsecdif0=[dbsecdif0,vector(1,ii)];
    end
    [dbsort,ind]=sort(dbsecdif0);
    ndbdif0=length(dbsort);
    nbj=1; 
    jj=1;
    a=[];
    for ii=1:ndbdif0-1
        if dbsort(ii)~=dbsort(ii+1)
            a=[a,nbj]; 
            nbj=1; 
            jj=jj+1;
        else
            nbj=nbj+1;
        end
    end
    a=[a,nbj];
    nDiams=length(a);
end