function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestSeqCostRebarCols,bestcxy,bestMr,bestPr,bestEff,bestDiagram,bestDistrRebar,...
      bestlistDiamRebar,bestRebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamGNN(b,...
      h,fcu,Cc,fy,rebarAvailable,loadConditions,pmin,pmax,HCols,ws,...
      ucfactors,NDbPreferences,Convplt,secs2Plt,nfigs)

MODELS_DIR = '/Users/lfvm94/Library/CloudStorage/OneDrive-Personal/CALDRECUST/Software/Package/CPyRO-HANet-Cols-MATLAB/Surrogate_models/Compiled_Models';

hanDir = fullfile(MODELS_DIR, 'HAN1');
xgbDir = fullfile(MODELS_DIR, 'XGBoost_As');
gatDir = fullfile(MODELS_DIR, 'GAT'); % For the XGBoost

DATASIZE='N_10000'; % this parameter indicates the size of the data with 
                    % which the model was trained. It is an identifier of which model to choose.

ncols=length(b);
[nloadsCol,~]=size(loadConditions(:,:,1));

npreferences = length(NDbPreferences);

ncallsCol=nloadsCol;

%% Optimization process
maxIter=ncols*npreferences*ncallsCol;

distRebarCols=cell(maxIter,ncols+1);
ListDiamCols=cell(maxIter,ncols+1);
RebarLowCol2Cut=cell(maxIter,ncols+1);
DiagramCols=cell(maxIter,ncols+1);
nbCols=zeros(ncols+1,3,maxIter);
CostRebarCols=zeros(maxIter,3);

bestDiagram = cell(1, ncols+1);
bestDistrRebar = cell(1, ncols+1);
bestlistDiamRebar = cell(1, ncols+1);

feasibleSolution=false;

iterHist=[];
performanceHist=[];
bestPerformance=inf;
iter=0;
for i=1:ncols
    for j=1:npreferences
        for k=1:ncallsCol
            preference = NDbPreferences(j);
            iter=iter+1;

            % Call the GNN
            Pu = loadConditions(k,2,i)';
            poc100=abs(Pu)/(0.45*b(i)*h(i)*fcu(i));
            Mux = loadConditions(k,3,i)';
            Muy = loadConditions(k,4,i)';
            ex = abs(Mux/Pu);
            ey = abs(Muy/Pu);

            %% Prediction HAN1
            Ao3Cols = predictHAN1([b(i),h(i),fcu(i),poc100,Pu,ex,ey,Mux,Muy], ...
                DATASIZE, hanDir, gatDir, xgbDir);
            
            if preference==0
                [As,WeightCol,Diam3,Nb3Cols,CS,CostRebar,sepRebarXY,...
                cxy,Mr,Eff,Diagram,DistrRebar,listDiamRebar,...
                isfeasible]=SAOptGNNColRCSym3DiamElmLS(b(i),h(i),HCols(i),fcu(i),...
                Cc(1),Cc(2),fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
                Ao3Cols',0,1);
            elseif preference==1
                [As,WeightCol,Diam3,Nb3Cols,CS,CostRebar,sepRebarXY,...
                cxy,Mr,Eff,Diagram,DistrRebar,listDiamRebar,...
                isfeasible]=SAOptGNNColRCSym1DiamElmLS(b(i),h(i),HCols(i),fcu(i),...
                Cc(1),Cc(2),fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
                Ao3Cols',0,1);
            elseif preference==2
                [As,WeightCol,Diam3,Nb3Cols,CS,CostRebar,sepRebarXY,...
                cxy,Mr,Eff,Diagram,DistrRebar,listDiamRebar,...
                isfeasible]=SAOptGNNColRCSym2DiamElmLS(b(i),h(i),HCols(i),fcu(i),...
                Cc(1),Cc(2),fy,rebarAvailable,loadConditions,pmin,pmax,ws,ucfactors,...
                Ao3Cols',0,1);
            end
            db1=Diam3(1);
            db2=Diam3(2);
            db3=Diam3(3);

            nb2 = Nb3Cols(2);
            nb3 = Nb3Cols(3);
            
            feasible = logical(isfeasible);
            
            if ~feasible
                continue;
            end
        
            dbc(iter,:)=[db1,db2,db3];
            nbc(iter,:)=[4,nb2,nb3];
        
            [sepMin,sepMax]=sepMinMaxColsHK13(max(dbc(iter,:)),20);
            
            %% Objective function
            [EffCols(iter,:),MrCols(iter,:),PrCols(iter,:),CSMultiCol(iter,:),AsCol(iter,:),distRebarCols(iter,:),...
            ListDiamCols(iter,:),RebarLowCol2Cut(iter,:),WsCols(iter,:),CostRebarCols(iter,:),...
            SeqCostRebarCols(:,:,iter),DiagramCols(iter,:),NeutrAxCols(iter,:),nbCols(:,:,iter),...
            cutHistCols(iter,:),constr(iter)]=MSColPRCRecSym3Diam(b,h,Cc,nbc(iter,:),dbc(iter,:),...
            HCols,ws,fy,fcu,loadConditions,ucfactors,rebarAvailable,sepMin,sepMax,...
            pmin,pmax);
            
            cost=CostRebarCols(iter,:);
            performance(iter,1)=sum(WsCols(iter,:));
            %% Constraints
            if all([performance(iter,1)<bestPerformance, constr(iter)==0])
                bestPerformance=performance(iter,1);
                bestWeight=WsCols(iter,:);
                bestdbc=dbc(iter,:);
                bestnb3=nbCols(:,:,iter);
                bestDiagram=DiagramCols(iter,:);
                bestRebarLowCol2Cut=RebarLowCol2Cut(iter,:);
                bestlistDiamRebar=ListDiamCols(iter,:);
                bestDistrRebar=distRebarCols(iter,:);
                
                bestcxy=NeutrAxCols(iter,:);
                bestEff=EffCols(iter,:);
                bestMr=MrCols(iter,:);
                bestPr=PrCols(iter,:);
                bestCS=CSMultiCol(iter,1);
                bestAs=AsCol(iter,:);
                bestCostRebar=CostRebarCols(iter,:);
                bestSeqCostRebarCols=SeqCostRebarCols(:,:,iter);
                bestCutHist=cutHistCols(iter,:);
                feasibleSolution=true;
            end
            iterHist=[iterHist,iter];
            performanceHist=[performanceHist,bestPerformance];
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

if ~feasibleSolution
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