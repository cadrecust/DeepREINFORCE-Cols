function [CS,CSSeq,CSSMSColSeq,CSSeqDbSizeDiffDim,CSSeqDbSizeDistrDim]=...
    CSMultiStoryColSystem(SplitSequence,DbSplitSequence,maxSizeSplit)
    
    Nseq=length(SplitSequence);
    %% Potential of Rebar Waste (optional - additional)
    PRW=0;
    for i=1:Nseq
        Ncol=SplitSequence(i);
        PRW=PRW+1/Nseq*(-log(abs(Ncol-3.5)/3.5));
    end
    
    %% Sequential constructability
    for i=1:Nseq-1
        % Sequential heterogeneity and regularity of rebar diameter sizes
        
        NDifDbDimSeq=0;
        NLargerDbDimSeq=0;
        for j=1:3
            if DbSplitSequence(i,j,1)~=DbSplitSequence(i+1,j,1)
                NDifDbDimSeq=NDifDbDimSeq+1;
            end
            if DbSplitSequence(i,j,1)<DbSplitSequence(i+1,j,1)
                
                NLargerDbDimSeq=NLargerDbDimSeq+1;
            end
        end
        CSSeqDbSizeDistrDim(1,i)=(1/(1+NLargerDbDimSeq))^0.5;
        CSSeqDbSizeDiffDim(1,i)=(1/(1+NDifDbDimSeq))^0.5;
        
        % Assembly 
        % NDifSMSCol = difItemVector(SplitSequence);
        % CDSMS=(1/NDifSMSCol)^(1/Ncols);
        % CSSMSColSeq(1,i)=0.5^(abs(SplitSequence(i)-SplitSequence(i+1))/...
        %    (maxSizeSplit-1));
        CSSMSColSeq(1,i)=sqrt(1-(abs(SplitSequence(i)-SplitSequence(i+1))/...
                                                    (maxSizeSplit)));
        
        CSSeq(1,i)=mean([CSSMSColSeq(1,i),...
                         CSSeqDbSizeDiffDim(1,i),...
                         CSSeqDbSizeDistrDim(1,i)]);
    end
    
    CSDbDifDim=mean(CSSeqDbSizeDiffDim);
    CSDbDistrDim=mean(CSSeqDbSizeDistrDim);
    CDSMS=mean(CSSMSColSeq);
    
    CS=mean([CDSMS,CSDbDifDim,CSDbDistrDim]);
end

function nItems = difItemVector(vector)
    nitemsVec=length(vector);
    dbsecdif0=[];
    for ii=1:nitemsVec
        dbsecdif0=[dbsecdif0,vector(1,ii)];
    end
    [dbsort,ind]=sort(dbsecdif0);
    ndbdif0=length(dbsort);
    nbj=1; 
    jj=1;
    a=[];
    for ii=1:ndbdif0-1
        if dbsort(ii)~=dbsort(ii+1)
            a=[a,nbj]; 
            nbj=1; 
            jj=jj+1;
        else
            nbj=nbj+1;
        end
    end
    a=[a,nbj];
    nItems=length(a);
end