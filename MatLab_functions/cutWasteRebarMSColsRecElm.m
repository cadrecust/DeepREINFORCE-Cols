function [netWaste,usedLengthStock,wasteLengthStock,wasteStockDb,numStocksUsed,...
    orderedDbUsed,LbDb,NNDb]=cutWasteRebarMSColsRecElm(nbMSCols,dbMSCols,...
    stockLength,ncols,HMSCols,fcu)
    
    % Group demands of rebar lengths
    DbCols=[];
    LbCols=[];
    NbCols=[];
    for i=1:ncols
        [NbDb,lengthsDb,usedDb]=demandsDbRebarColsRecElm(nbMSCols(i,:),...
                                    dbMSCols(i,:),HMSCols,ncols,i,fcu(i));
        DbCols = [DbCols,usedDb] ;
        LbCols = [LbCols,lengthsDb];
        NbCols = [NbCols, NbDb];
    end
    
    [NrepDbCols,orderedDbUsed,nDiams] = difDiamSizesLayers(DbCols);
    usedLengthStock=cell(nDiams,1);
    wasteLengthStock=cell(nDiams,1);
    LbDb=cell(nDiams,1);
    NNDb=cell(nDiams,1);
    
    [~,idxDb]=sort(DbCols);
    OrderedLbDbRep = LbCols(idxDb);
    OrderedNbDbRep = NbCols(idxDb);
    totalStock=0;
    totalUnusedStock=0;
    cumNbDb=0;
    for i=1:nDiams
        nRebarLengthsDb=NrepDbCols(i);
        NLdb=OrderedLbDbRep(cumNbDb+1:cumNbDb+nRebarLengthsDb);
        NNdb=OrderedNbDbRep(cumNbDb+1:cumNbDb+nRebarLengthsDb);
        LbDb{i}=NLdb;
        NNDb{i}=NNdb;
        [usedLengthStockDbi,wasteLengthStockDbi,numStocksUsedDbi]=...
            rebarCuttingWaste(stockLength,NLdb,NNdb);

        usedLengthStock{i} =  usedLengthStockDbi ;
        wasteLengthStock{i} =  wasteLengthStockDbi ;
        wasteStockDb(i)= sum(wasteLengthStockDbi) / ...
                            (numStocksUsedDbi*stockLength);

        totalUnusedStock = totalUnusedStock + ...
                       sum(wasteLengthStockDbi)*orderedDbUsed(i)^2*pi/4;
        
        totalStock= totalStock + ...
                    numStocksUsedDbi*stockLength*orderedDbUsed(i)^2*pi/4;

        numStocksUsed(i) = numStocksUsedDbi ;

        cumNbDb = cumNbDb + nRebarLengthsDb ;
    end
    netWaste = totalUnusedStock / totalStock ;
end

function [a,newVector,nDiams] = difDiamSizesLayers(vector)
    [dbsort,ind]=sort(vector);
    ndbdif0=length(dbsort);
    nbj=1; 
    jj=1;
    a=[];
    newVector=[];
    for ii=1:ndbdif0-1
        if dbsort(ii)~=dbsort(ii+1)
            a=[a,nbj]; 
            newVector=[newVector,dbsort(ii)];
            nbj=1; 
            jj=jj+1;
        else
            nbj=nbj+1;
        end
    end
    a=[a,nbj];
    newVector=[newVector,dbsort(ndbdif0)];
    nDiams=length(a);
end