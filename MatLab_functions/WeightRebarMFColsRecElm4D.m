function WsRebarColElm=WeightRebarMFColsRecElm4D(nb4UCol,db4,ws,Hc,fcu,ncols,colNo)
    
    ab1=db4(1)^2*pi/4;
    ab2=db4(2)^2*pi/4;
    ab3=db4(3)^2*pi/4;
    ab4=db4(4)^2*pi/4;
    As=(nb4UCol(1)*ab1+nb4UCol(2)*ab2+nb4UCol(3)*ab3+nb4UCol(4)*ab4);
    
    Ldb=anchorBondLenCols(fcu,max(db4));
    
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