function [demandsNb2Cut,lengths2Cut,usedDb,demandsNb2Keep,lengths2Keep]=...
					demandsDbRebarMSColsRec(nb4LCol,nb4UCol,dbn,Hcol,fcu)
    
    nbgroups=size(nb4LCol,2);

    if nbgroups==3
        NbDemand=[nb4UCol(1,1),2*nb4UCol(1,2),2*nb4UCol(1,3)];
    elseif nbgroups==4
        NbDemand=[nb4UCol(1,1),nb4UCol(1,2),nb4UCol(1,3),nb4UCol(1,4)];
    end
    ii=0;
    nb2Cut=nb4LCol-nb4UCol;
    DDif0=(nb4LCol>0).*dbn;
    for i=1:nbgroups
        dbi=DDif0(i);
        if dbi>0
            ii=ii+1;
            Ldb(i)=anchorBondLenCols(fcu,dbi);
            
            Lb2Cut=(0.5*Hcol+Ldb(i));
            Lbkeep=Hcol(1);
            
            demandsNb2Cut(1,ii)=nb2Cut(i);
            lengths2Cut(1,ii)=Lb2Cut;

            demandsNb2Keep(1,ii)=NbDemand(i);
            lengths2Keep(1,ii)=Lbkeep;

            usedDb(1,ii)=dbi;
        end
    end
end