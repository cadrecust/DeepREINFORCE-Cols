function [optAs,nbnew3,EffOpt,PrOpt,MrOpt,OptDiagram,OptNA,OptDistrRebarNew,...
    OptRebarLowCol2Cut,OptBarDiamListNew,cutFeasible]=OptimAsCutsMSColsRec...
    (bUpperCol,hUpperCol,dbcol,dhcol,fcuUpperCol,fy,nb3LowCol,db3,loadsUpCol,...
    distrRebarLowCol,sepMax,pmin,pmax)

sfacB=bUpperCol/(bUpperCol+dbcol);
sfacH=hUpperCol/(hUpperCol+dhcol);
distrRebarLowCol(:,1)=distrRebarLowCol(:,1)*sfacB;
distrRebarLowCol(:,2)=distrRebarLowCol(:,2)*sfacH;

Es=fy/0.00217;
Amin=pmin*bUpperCol*hUpperCol;
Amax=pmax*bUpperCol*hUpperCol;

AsLowCol=nb3LowCol(1)*db3(1).^2*pi/4+...
    2*nb3LowCol(2)*db3(2).^2*pi/4+...
    2*nb3LowCol(3)*db3(3).^2*pi/4;
As0=AsLowCol;

nbLowCol2=nb3LowCol(2);
nbLowCol3=nb3LowCol(3);
if mod(nbLowCol2,2)==0
    ctb=2;
else
    ctb=1;
end
if mod(nbLowCol3,2)==0
    clr=2;
else
    clr=1;
end

cutFeasible=false;
for i=0:ctb:nb3LowCol(2)
    for j=0:clr:nb3LowCol(3)
        nbTB2Cut=i;
        nbLR2Cut=j;
        nb3Col=[4,nbLowCol2-nbTB2Cut,nbLowCol3-nbLR2Cut];
        
        nb2new=nb3Col(2);
        nb3new=nb3Col(3);
        
        [rebarLowCol2Cut,distrRebarNew,barDiamListNew,sepRebarTB,sepRebarLR]=...
        redistRebarColSym3Diam(distrRebarLowCol,nbLowCol2,nbLowCol3,db3,...
        nbTB2Cut,nbLR2Cut);
        
        As=nb3Col(1)*db3(1).^2*pi/4+...
            2*nb3Col(2)*db3(2).^2*pi/4+...
            2*nb3Col(3)*db3(3).^2*pi/4;
        
        [tabEff,iloadmax,maxLoadCondition,maxgamma,diagram,...
        rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecSym3Diam...
        (bUpperCol,hUpperCol,loadsUpCol,db3,80,fy,fcuUpperCol,Es,4,nb2new,...
        nb3new,distrRebarNew);
        
        Eff=tabEff(iloadmax,5);
        Pr=tabEff(iloadmax,3);
        Mr=tabEff(iloadmax,4);
        
        if all([As<As0,sepRebarTB<=sepMax,sepRebarLR<=sepMax,...
                As>=Amin,As<=Amax,Eff<1]) 
            As0=As;
            EffOpt=Eff;
            PrOpt=Pr;
            MrOpt=Mr;
            OptDiagram=diagram;
            OptNA=NeutrAx;
            nbnew3=nb3Col;
            OptDistrRebarNew=distrRebarNew;
            OptBarDiamListNew=barDiamListNew;
            OptRebarLowCol2Cut=rebarLowCol2Cut;
            cutFeasible=true;
        end
    end
end

if cutFeasible==0 % when no cut is feasible, then the original design is
                  % considered
    nbnew3=nb3LowCol;
    nb1new=nbnew3(1);
    nb2new=nbnew3(2);
    nb3new=nbnew3(3);
    
    OptDistrRebarNew=distrRebarLowCol;
    OptRebarLowCol2Cut=zeros(size(distrRebarLowCol,1),1);
    OptBarDiamListNew=[repmat(db3(1),nb1new,1);
                       repmat(db3(2),2*nb2new,1);
                       repmat(db3(3),2*nb3new,1)];
    
    [tabEff,iloadmax,maxLoadCondition,maxgamma,OptDiagram,...
    rotdispositionRebar,rotSection,NeutrAx]=multiDiagAxisColRecSym3Diam...
    (bUpperCol,hUpperCol,loadsUpCol,db3,80,fy,fcuUpperCol,Es,nb1new,nb2new,nb3new,...
    OptDistrRebarNew);

    Eff=tabEff(iloadmax,5);
    Pr=tabEff(iloadmax,3);
    Mr=tabEff(iloadmax,4);

    optAs=AsLowCol;
    EffOpt=Eff;
    PrOpt=Pr;
    MrOpt=Mr;
    OptNA=NeutrAx;
else
    optAs=As0;
end