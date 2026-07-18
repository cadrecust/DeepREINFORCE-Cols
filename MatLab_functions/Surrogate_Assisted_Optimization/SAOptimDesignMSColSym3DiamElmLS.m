function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar]=...
      SAOptimDesignMSColSym3DiamElmLS(b,h,fcu,Ccx,Ccy,fy,rebarAvailable,...
      loadConditions,pmin,pmax,HCols,ws,ucfactors,WfaConstr,Ao3Cols,Convplt,secs2Plt,...
      nfigs)

%% Optimization variables 
ndiam=size(rebarAvailable,1);

%% Optimization process
ncols=size(b,2);
iterHist=[];
performanceHist=[];
feasibleSolution=false;
bestPerformance=inf;

Cc=[Ccx,Ccy];
nCombos=ndiam^2;
distRebarCols=cell(nCombos,ncols+1);
ListDiamCols=cell(nCombos,ncols+1);
DiagramCols=cell(nCombos,ncols+1);
nbCols=zeros(ncols+1,3,nCombos);
ComboMatrix=zeros(nCombos,2);
performance=zeros(nCombos,1);

% Double loop for linear search of optimum design
for i=1:ndiam
    for j=1:ndiam
        k=(i-1)*ndiam+j;
        ComboMatrix(k,:)=[i,j];
        position=ComboMatrix(k,:);
        db1=assignDbAvailable(rebarAvailable,sqrt(Ao3Cols(1,1)/pi));
        db2=rebarAvailable(position(1),2);
        db3=rebarAvailable(position(2),2);

        ab2=db2^2*pi/4;
        ab3=db3^2*pi/4;

        nb1=4;
        nb2=ceil((Ao3Cols(1,2)/2)/ab2);
        nb3=ceil((Ao3Cols(1,3)/2)/ab3);

        dbc(k,:)=[db1,db2,db3];
        nbc(k,:)=[nb1,nb2,nb3];
        [sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(k,:)),20);

        %% Objective function
        [EffCols(k,:),MrCols(k,:),CSMultiCol(k,:),AsCol(k,:),distRebarCols(k,:),...
        ListDiamCols(k,:),WsCols(k,:),CostRebarCols(k,:),DiagramCols(k,:),...
        NeutrAxCols(k,:),nbCols(:,:,k),cutHistCols(k,:),constr(k,1)]=...
        OptimMultiColRecSym3Diam(b,h,Cc,nbc(k,:),dbc(k,:),HCols,ws,fy,fcu,...
        loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,pmin,pmax,WfaConstr);
        
        performance(k,1)=sum(WsCols(k,:));
    end
end

for i=1:ndiam
    for j=1:ndiam
        k=(i-1)*ndiam+j;
        %% Constraints
        if all([performance(k,1)<bestPerformance, ...
                constr(k,1)==0])

            bestPerformance=performance(k,1);
            bestPosition=ComboMatrix(k,:);
            bestWeight=WsCols(k,:);
            bestdbc=dbc(k,:);
            bestnb3=nbCols(:,:,k);
            bestDiagram=DiagramCols(k,:);
            bestcxy=NeutrAxCols(k,:);
            bestEff=EffCols(k,:);
            bestMr=MrCols(k,:);
            bestCS=CSMultiCol(k,:);
            bestAs=AsCol(k,:);
            bestlistDiamRebar=ListDiamCols(k,:);
            bestDistrRebar=distRebarCols(k,:);
            bestCostRebar=CostRebarCols(k,:);
            bestCutHist=cutHistCols(k,:);
            feasibleSolution=true;
        end
        performanceHist=[performanceHist,bestPerformance];
        iterHist=[iterHist,k];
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
    bestPosition=zeros(1,3);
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