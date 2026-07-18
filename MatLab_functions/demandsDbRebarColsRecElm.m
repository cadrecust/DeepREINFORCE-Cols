function [demands,lengths,usedDb]=demandsDbRebarColsRecElm(nbCols,dbn,Hc,...
                                    ncols,colNo,fcu)
    
    nbgroups=length(nbCols);
    if nbgroups==3
        NbDemand=[nbCols(1),2*nbCols(2),2*nbCols(3)];
    elseif nbgroups==4
        NbDemand=[nbCols(1),nbCols(2),nbCols(3),nbCols(4)];
    end
    
    DDif0=(nbCols>0).*dbn;
    ii=0;
    for i=1:nbgroups
        dbi=DDif0(i);
        if dbi>0
            ii=ii+1;
            if all([colNo==1,ncols>1])
                Lb1=(0.5*Hc(colNo));
                Ldb=anchorBondLenCols(fcu,dbi)+Lb1;
            elseif all([colNo==1,ncols==1])
                Lb1=Hc(colNo);
                Ldb=Lb1;
            elseif all([colNo>1,colNo<ncols])
                Lb1=(0.5*Hc(colNo-1)+0.5*Hc(colNo));
                Ldb=anchorBondLenCols(fcu,dbi)+Lb1;
            elseif all([colNo==ncols,ncols>1])
                Lb1=(0.5*Hc(colNo-1)+Hc(colNo));
                Ldb=Lb1;
            end
            Nbi=NbDemand(i);
            demands(1,ii)=Nbi;
            lengths(1,ii)=Ldb;
            usedDb(1,ii)=dbi;
        end
    end
end