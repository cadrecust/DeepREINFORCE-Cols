function [netWaste,usedLengthStock,wasteLengthStock,wasteStockDb,numStocksUsed,...
    orderedDbUsed,LbDb,NNDb]=cutWasteRebarMSColsRecPRC(nbMSCols,dbMSCols,...
    stockLength,HMSCols,fcu)
    
    ncols=size(nbMSCols,1)-1;
    
    nbgroups=size(nbMSCols,2);
    if nbgroups==3
        NbDemand=[nbMSCols(1,1),2*nbMSCols(1,2),2*nbMSCols(1,3)];
    elseif nbgroups==4
        NbDemand=[nbMSCols(1,1),nbMSCols(1,2),nbMSCols(1,3),nbMSCols(1,4)];
    end
    
    % Group demands of rebar lengths
    LbCols=[];
    NbCols=[];
    DbCols=[];
    Hcum=0;
    
    
    for i=1:ncols
        [NbDb2Cut,lengthsDb2Cut,usedDb,NbDb2Keep,lengthsDb2Keep]=...
          demandsDbRebarMSColsRec(nbMSCols(i,:),nbMSCols(i+1,:),...
          dbMSCols(1,:),HMSCols(i),fcu);
        
        DbCols=[DbCols,usedDb];
        if i==ncols
            %{
            LbCols = [LbCols,Hcum+lengthsDb2Cut];
            NbCols = [NbCols, NbDb2Cut];

            LbCols = [LbCols,Hcum+lengthsDb2Keep];
            NbCols = [NbCols, NbDb2Keep];
            DbCols=[DbCols,usedDb];
            %}
            
            LbCols = [LbCols,repmat(sum(HMSCols),1,nbgroups)];
            NbCols = [NbCols, nbMSCols(i,:)];
            
        elseif i<ncols
            LbCols = [LbCols,Hcum+lengthsDb2Cut];
            NbCols = [NbCols, NbDb2Cut];
        end
        Hcum = Hcum + HMSCols(i);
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