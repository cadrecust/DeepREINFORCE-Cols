function [CS,CS1,CS2,CS1Col,CS2Col]=CSRebarMultiColsRec3DSymN(b,h,...
                                        D,nb3Cols,dbmin,sepMin,Cc)
dvs=10; % mm
Ccx=Cc(1);
Ccy=Cc(2);

WND=[0.6];
WNB=[0.4];
WDS=[0.5];
WNC=[0.6];

%% Number of Different Diameters sizes
ND = difDiamSizesLayers(D);
CSND=(1/ND);
ncols=max(size(b));

for i=2:ncols+1
	%% Assembly, placing
    bpxy=b(i-1)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
    hpxy=h(i-1)-2*Ccy-2*dvs-2*sepMin-2*dbmin;
    nbmaxY=(hpxy+sepMin)/(sepMin+dbmin);
    nbmaxX=(bpxy+sepMin)/(sepMin+dbmin);

    % Number of Rebars
    NBLC=nb3Cols(i-1,:);
    NBUC=nb3Cols(i,:);
    NR=2*NBLC(2)+2*NBLC(3);
    NRmax=2*nbmaxX+2*nbmaxY;
    
    CSNB=(1-min((NR/NRmax),1));

    CSNBCol(i-1)=CSNB^WNB(1);
	
    %% Cutting/Bending
    % Diameter to cut and/or bend
    CDS=(dbmin/(max(D)))^0.5;
    
    % Number of rebars to cut
    NBX2C=abs(NBLC(2)-NBUC(2));
    NBY2C=abs(NBLC(3)-NBUC(3));
    if sum(NBLC(2:3))==0
        CSNC=1;
    else
        CSNC=1-(NBX2C+NBY2C)/(NBLC(2)+NBLC(3));
    end
    
    % Irregularity of cutting lengths
    NDXY = difDiamSizesLayers(D(2:3));
    NDCut=0;
    if all([NBX2C>0,NBY2C>0])
        if NDXY==2
            NDCut=2;
        else
            NDCut=1;
        end
    elseif all([NBX2C==0,NBY2C>0])
            NDCut=1;
    elseif all([NBX2C>0,NBY2C==0])
        NDCut=1;
    elseif all([NBX2C==0,NBY2C==0])
        NDCut=0;
    end

    if NDCut>0
        CSDC=(1/NDCut)^0.5;
        CS1=1/3*(CDS^WDS(1)+CSNC^WNC(1)+CSDC);
    else
        CS1=CDS^WDS(1); % if there are no cuts, then only the diameter is considered 
                 % to account for the complexity of bending and assembly
    end
    CS1Col(i-1)=CS1;
    
end
%% CS - Assembly and placing
CS2=1/2*(mean(CSNBCol)+CSND^WND(1));
CS2Col=0.5*(CSNBCol+CSND^WND);

%% CS - Cutting and bending
CS1=mean(CS1Col);

%% Constructability Score
CS=1/2*(CS1+CS2);
    
end

function nDiams = difDiamSizesLayers(vector)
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
    nDiams=length(a);
end