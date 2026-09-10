function WsRebarCol=WeightRebarMFColsRec(nb3LCol,nb3UCol,db3,ws,Hcol,...
                                        fcu)
    
    nb2Cut=nb3LCol-nb3UCol;
    
    Ldb=anchorBondLenCols(fcu,db3);
    
    Wnb2Cut=(nb2Cut(1)*db3(1)^2*pi/4*(0.5*Hcol+Ldb(1))+...
            2*nb2Cut(2)*db3(2)^2*pi/4*(0.5*Hcol+Ldb(2))+...
            2*nb2Cut(3)*db3(3)^2*pi/4*(0.5*Hcol+Ldb(3)))*ws;
        
    AsUCol=nb3LCol(1)*db3(1)^2*pi/4+...
           2*nb3LCol(2)*db3(2)^2*pi/4+...
           2*nb3LCol(3)*db3(3)^2*pi/4;
    Wnbkeep=AsUCol*Hcol(1)*ws;
    
    WsRebarCol=Wnbkeep+Wnb2Cut;
end