function [bestWs,bestWeight,bestAs,bestdbc,bestnb4,bestCS,bestCostRebar,...
      bestcxy,bestMr,bestEff,bestDiagram,bestDistrRebar,bestlistDiamRebar]=...
      OptimDesignMSColAsym4DiamPSOElm(b,h,fcu,Ccx,Ccy,fy,rebarAvailable,...
      loadConditions,pmin,pmax,HCols,ws,ucfactors,WfaConstr,Convplt,secs2Plt,...
      nfigs)
  
ncols=length(HCols);
bestDistrRebar=cell(1,ncols);
bestlistDiamRebar=cell(1,ncols);
bestDiagram=cell(1,ncols);
dbcMSCol=[];
for i=1:ncols
    [bestAs(1,i),bestWeight(1,i),bestdbc(i,:),bestnb4(i,:),bestCS(1,i),...
    bestCostRebar(1,i),sepRebarXY,bestcxy(1,i),bestMr(1,i),bestEff(1,i),...
    bestDiagram{i},bestDistrRebar{i},bestlistDiamRebar{i},bestIdxLoad(1,i),...
    isfeasible(i)]=OptimDesignRCCol4DiamPSO(b(i),h(i),HCols,fcu(i),Ccx,Ccy,...
    fy,rebarAvailable,loadConditions(:,:,i),pmin,pmax,ws,ucfactors,WfaConstr,...
    Convplt,i);
    
    dbcMSCol=[dbcMSCol,bestdbc(i,:)];
end
bestWs=sum(bestWeight);

%% Overall constructability and cost

[bestCS(1,ncols+1),CS1,CS2]=CSRebarElemMSColsRec4Diam(b,h,dbcMSCol,12,...
 bestnb4(:,1),bestnb4(:,2),bestnb4(:,3),bestnb4(:,4),[Ccx,Ccy],...
 WfaConstr);
                        
% Construction cost, considering constructability with cuts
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

UCost=UCostRebarPrefab1(ucwire,uclinks,ucrebar,quantwire,quantlinks,...
                      ucManCutBend,ucLorry,quantLorry,perfManCutBend/CS1,...
                      ucManTyeAssem,perfManTyeAssem/CS2);

bestCostRebar(1,ncols+1)=UCost*bestWs;

if sum(isfeasible)==0
    bestWs=1e15;
    bestWeight=zeros(1,ncols);
    bestdbc=zeros(ncols,4);
    bestnb4=zeros(ncols,4);
    bestDiagram=cell(1,ncols);
    bestcxy=zeros(1,ncols);
    bestEff=zeros(1,ncols);
    bestMr=zeros(1,ncols);
    bestCS=zeros(1,ncols+1);
    bestAs=zeros(1,ncols);
    bestlistDiamRebar=cell(1,ncols);
    bestDistrRebar=cell(1,ncols);
    bestCostRebar=zeros(1,ncols+1);
    bestIdxLoad=zeros(1,ncols+1);
end

if all([sum(isfeasible)==ncols,isempty(secs2Plt)==0])
    nsecs=length(secs2Plt);
    for i=1:nsecs
        sec=secs2Plt(i);
        Mux=loadConditions(bestIdxLoad(i),3,sec);
        Muy=loadConditions(bestIdxLoad(i),4,sec);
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
        
        PlotUniAxRecSecRebarCols(CoordCorners,loadConditions(bestIdxLoad(i),:,i),...
          cell2mat(bestDiagram(1,i)),cell2mat(bestDistrRebar(1,i)),b(i),h(i),...
          cell2mat(bestlistDiamRebar(1,i)),gamma,nfigs(i),sec)
    end
end