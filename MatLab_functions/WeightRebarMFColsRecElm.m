function WsRebarColElm=WeightRebarMFColsRecElm(nb3UCol,db3,ws,Hc,fcu,ncols,colNo)
    
    ab1=db3(1)^2*pi/4;
    ab2=db3(2)^2*pi/4;
    ab3=db3(3)^2*pi/4;
    As=(nb3UCol(1)*ab1+2*nb3UCol(2)*ab2+2*nb3UCol(3)*ab3);
    
    Ldb=anchorBondLenCols(fcu,max(db3));
    
    if all([colNo==1,ncols>1])
        WsRebarColElm=As*(0.5*Hc(colNo)+Ldb)*ws;
    elseif all([colNo==1,ncols==1])
        WsRebarColElm=As*Hc(colNo)*ws;
    elseif all([colNo>1,colNo<ncols])
        WsRebarColElm=As*(0.5*Hc(colNo-1)+0.5*Hc(colNo)+Ldb)*ws;
    elseif all([colNo==ncols,ncols>1])
        WsRebarColElm=As*(0.5*Hc(colNo-1)+Hc(colNo))*ws;
    end
end
