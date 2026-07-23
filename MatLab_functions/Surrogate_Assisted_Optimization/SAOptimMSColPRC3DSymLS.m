function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar,...
      bestRebarLowCol2Cut]=SAOptimMSColPRC3DSymLS(b,h,fcu,Ccx,Ccy,fy,...
      rebarAvailable,loadConditions,pmin,pmax,HCols,ws,ucfactors,WfaConstr,...
      Ao3Cols,Convplt,secs2Plt,nfigs)

%% Optimization process
ncols=size(b,2);
iterHist=[];
performanceHist=[];
feasibleSolution=false;
bestPerformance=inf;

%% Optimization variables 
ndiam=size(rebarAvailable,1);
dbmin=rebarAvailable(1,2);
sepMinDbmin=sepMinMaxHK13(dbmin,20,0);
dvs=10;
bpxy=max(b)-2*Ccx-2*dvs-2*sepMinDbmin-2*dbmin;
nbmaxY=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);
nbmaxX=(bpxy+sepMinDbmin)/(sepMinDbmin+dbmin);

nCombos=ndiam^2;
ComboMatrix=zeros(nCombos,2);
performance=zeros(nCombos,1);

Cc=[Ccx,Ccy];
distRebarCols=cell(nCombos,ncols+1);
ListDiamCols=cell(nCombos,ncols+1);
DiagramCols=cell(nCombos,ncols+1);
RebarCol2Cut=cell(nCombos,ncols+1);
nbCols=zeros(ncols+1,3,nCombos);
% Double loop for linear search of optimum design
for i=1:ndiam
    for j=1:ndiam
        k=(i-1)*ndiam+j;
        ComboMatrix(k,:)=[i,j];
        position=ComboMatrix(k,:);
        
        nb1=4;
        db0=sqrt(Ao3Cols(1,1)/pi);
        db1=assignDbAvailable(rebarAvailable,db0);
        db2=rebarAvailable(position(1),2);
        db3=rebarAvailable(position(2),2);
        
        ab1=db1^2*pi/4;
        ab2=db2^2*pi/4;
        ab3=db3^2*pi/4;
        nb2=max([ceil((Ao3Cols(1,2)/2)/ab2),0]);
        nb3=max([ceil((Ao3Cols(1,3)/2)/ab3),0]);

        nb=nb1+2*nb2+2*nb3;
        dbc(k,:)=[db1,db2,db3];
        nbc(k,:)=[nb1,nb2,nb3];
        [sepMin(k,1),sepMax(k,1)]=sepMinMaxColsHK13(max(dbc(k,:)),20);
        
        %% Objective function
        [EffCols(k,:),MrCols(k,:),CSMultiCol(k,:),AsCol(k,:),distRebarCols(k,:),...
        ListDiamCols(k,:),RebarLowCol2Cut(k,:),WsCols(k,:),CostRebarCols(k,:),...
        DiagramCols(k,:),NeutrAxCols(k,:),nbCols(:,:,k),cutHistCols(k,:),...
        constr(k)]=MSColPRCRecSym3Diam(b,h,Cc,nbc(k,:),dbc(k,:),HCols,ws,fy,fcu,...
        loadConditions,ucfactors,rebarAvailable,sepMin(k,1),sepMax(k,1),pmin,pmax,WfaConstr);
        
        performance(k)=sum(WsCols(k,:));
        
        CSMultiColk=CSMultiCol(k,:);
        %% Constraints
        if all([performance(k)<bestPerformance, constr(k)==0])
            
            bestPerformance=performance(k);
            bestWeight=WsCols(k,:);
            bestdbc=dbc(k,:);
            bestnb3=nbCols(:,:,k);
            bestDiagram=DiagramCols(k,:);
            bestcxy=NeutrAxCols(k,:);
            bestEff=EffCols(k,:);
            bestMr=MrCols(k,:);
            bestCS=CSMultiCol(k,:);
            bestAs=AsCol(k,:);
            bestRebarLowCol2Cut=RebarLowCol2Cut(k,:);
            bestlistDiamRebar=ListDiamCols(k,:);
            bestDistrRebar=distRebarCols(k,:);
            bestCostRebar=CostRebarCols(k,:);
            bestCutHist=cutHistCols(k,:);
            feasibleSolution=true;
        end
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
    bestCS=zeros(1,ncols+1);
    bestAs=zeros(1,ncols+1);
    bestRebarLowCol2Cut=cell(1,ncols+1);
    bestlistDiamRebar=cell(1,ncols+1);
    bestDistrRebar=cell(1,ncols+1);
    bestCostRebar=zeros(1,ncols+1);
            
end

if feasibleSolution && isempty(secs2Plt)==0
    nsecs=length(secs2Plt);
    for k=1:nsecs
        if k>ncols
            idxCol=ncols;
        else
            idxCol=k;
        end
        sec=secs2Plt(k);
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
        
        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(:,:,k),...
          cell2mat(bestDiagram(1,k)),cell2mat(bestDistrRebar(1,k)),b(idxCol),h(idxCol),...
          cell2mat(bestlistDiamRebar(1,k)),gamma,nfigs(k),sec)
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
    
    for k=1:nd-1
        if all([rebarAvailable(k+1,2)>=db0,rebarAvailable(k,2)<=db0])
            db=rebarAvailable(k,2);
        end
    end
end