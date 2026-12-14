function [bestPerformance,bestWeight,bestAs,bestdbc,bestnb3,bestCS,bestCostRebar,...
      bestSeqCostRebarCols,bestcxy,bestMr,bestPr,bestEff,bestDiagram,bestDistrRebar,...
      bestlistDiamRebar,bestRebarLowCol2Cut]=OptimDesignMSColPRCSym3DiamAgent(b,...
      h,fcu,Cc,fy,rebarAvailable,loadConditions,pmin,pmax,HCols,ws,...
      ucfactors,nloadsAgent,NDbPreferences,Convplt,secs2Plt,nfigs)

% One-time setup (adjust path) - To load agents
% Point to the Mac venv Python (for windows: Scripts\python.exe)
% Do this at the start of a MATLAB session (before any py. call)

pyenv('Version', '/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake/venv/bin/python', ...
      'ExecutionMode', 'OutOfProcess');

% Folder that contains SAC_Rebar.py
modpath = '/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake';
if count(py.sys.path, modpath) == 0
    insert(py.sys.path, int32(0), modpath);
end
py.importlib.import_module('SAC_Rebar');

ncols=length(b);
[nloadsCol,~]=size(loadConditions(:,:,1,1));

npreferences = length(NDbPreferences);

ncallsCol=nloadsCol/nloadsAgent;
maxIter=ncols*npreferences*ncallsCol;

%% Optimization process

distRebarCols=cell(maxIter,ncols+1);
ListDiamCols=cell(maxIter,ncols+1);
RebarLowCol2Cut=cell(maxIter,ncols+1);
DiagramCols=cell(maxIter,ncols+1);
nbCols=zeros(ncols+1,3,maxIter);
CostRebarCols=zeros(maxIter,3);

iterHist=[];
performanceHist=[];
bestPerformance=inf;
iter=0;
for i=1:ncols
    for j=1:npreferences
        for k=1:ncallsCol
            preference = NDbPreferences(j);
            iter=iter+1;

            i1=(k-1)*nloadsAgent+1;
            i2=(k)*nloadsAgent;

            % Call the agent
            
            Pu = loadConditions(i1:i2,2,i)';
            Mux = loadConditions(i1:i2,3,i)';
            Muy = loadConditions(i1:i2,4,i)';
                
            % Now you can call it
            result = py.SAC_Rebar.design_column(b(i), h(i), fcu(i), Pu, Mux, Muy, preference);
            
            db1 = double(result{'db1'});
            db2 = double(result{'db2'});
            db3 = double(result{'db3'});
            nb2 = double(result{'nb2'});
            nb3 = double(result{'nb3'});
            As  = double(result{'As'});
            Eff = double(result{'Eff'});
            feasible = logical(result{'feasible'});
            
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
                bestcxy=NeutrAxCols(iter,:);
                bestEff=EffCols(iter,:);
                bestMr=MrCols(iter,:);
                bestPr=PrCols(iter,:);
                bestCS=CSMultiCol(iter,1);
                bestAs=AsCol(iter,:);
                bestRebarLowCol2Cut=RebarLowCol2Cut(iter,:);
                bestlistDiamRebar=ListDiamCols(iter,:);
                bestDistrRebar=distRebarCols(iter,:);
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
    for iter=1:nsecs
        if iter>ncols
            idxCol=ncols;
        else
            idxCol=iter;
        end
        sec=secs2Plt(iter);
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
        
        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(:,:,iter),...
          cell2mat(bestDiagram(1,iter)),cell2mat(bestDistrRebar(1,iter)),b(idxCol),h(idxCol),...
          cell2mat(bestlistDiamRebar(1,iter)),gamma,nfigs(iter),sec)
    end
end