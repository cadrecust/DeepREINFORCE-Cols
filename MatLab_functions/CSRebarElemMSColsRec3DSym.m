function [CS,CS1,CS2]=CSRebarElemMSColsRec3DSym(b,h,D,dbmin,NBX,NBY,...
                                           Cc,WfaConstr)
    dvs=10; % mm
    Ccx=Cc(1);
    Ccy=Cc(2);

    WND=WfaConstr(1);
    WNB=WfaConstr(2);
    WDS=WfaConstr(3);
    WNC=WfaConstr(4);

    ncols=length(b);
    %% Number of Different Diameters
    ND = difDiamSizesLayers(D);
    CSND=(1/ND);
    [sepMin,~]=sepMinMaxHK13(dbmin,20,0);
    for i=2:ncols+1
        %% Assembly, placing
        bpxy=b(i-1)-2*Ccx-2*dvs-2*sepMin-2*dbmin;
        hpxy=h(i-1)-2*Ccy-2*dvs-2*sepMin-2*dbmin;
        NBmaxY=(hpxy+sepMin)/(sepMin+dbmin);
        NBmaxX=(bpxy+sepMin)/(sepMin+dbmin);

        %% Number of Rebars
        NR=2*NBX(i-1,1)+2*NBY(i-1,1);
        NRmax=2*NBmaxX+2*NBmaxY;

        CSNB=(1-min((NR/NRmax),1));

        % Irregularity of rebar distribution between adjacent columns
        if i<=ncols
            nb11 = NBX(i-1,1) ;
            nb12 = NBY(i-1,1) ;
            nb21 = NBX(i,1);
            nb22 = NBY(i,1);

            s11=(b(i-1)-2*Cc-20)/(nb11+2-1); 
            s12=(h(i-1)-2*Cc-20)/(nb12+2-1); 

            s21=(b(i)-2*Cc-20)/(nb21+2-1); 
            s22=(h(i)-2*Cc-20)/(nb22+2-1); 

            k1 = mod(max(s11,s21),min(s11,s21))/(0.5*max(s11,s21));
            k2 = mod(max(s12,s22),min(s12,s22))/(0.5*max(s12,s22));
            if max(nb11,nb21)>0
                unb1=min(nb11,nb21)/max(nb11,nb21);
            else
                unb1=1;
            end
            if max(nb12,nb22)>0
                unb2=min(nb12,nb22)/max(nb12,nb22);
            else
                unb2=1;
            end
            CS_NB1NB2=0.5*(unb1^exp(k1-0.8)+...
                            unb2^exp(k2-0.8));
        else
            CS_NB1NB2=1;
        end

        % CS - Assembly and placing
        CSNBCol(i-1)=1/2*(CSNB^WNB(1)+CS_NB1NB2);

        %% Cutting/Bending
        % Rebar diameter size
        CDS=(dbmin/(max(D)))^0.5;

        % Number of rebars to cut
        if i<=ncols
		    NBLC=[NBX(i-1,1),NBY(i-1,1)];
		    NBUC=[NBX(i,1),NBY(i,1)];
		    
		    NBX2C=NBLC(1)-NBUC(1);
		    NBY2C=NBLC(2)-NBUC(2);
		    if sum(NBLC(1:2))==0
			    CSNC=1;
		    else
			    CSNC=1-(NBX2C+NBY2C)/(NBLC(1)+NBLC(2));
            end
        else
            CSNC=1;
        end

        % Irregularity of cutting lengths
        NDCut=ND;

        CSDC=(1/NDCut)^0.5;

        % CS - Cutting and bending
        CS1Col(i-1)=1/3*(CDS^WDS(1)+CSNC^WNC(1)+CSDC);
    end

    %% Assembly, placing
    CS2=1/2*(mean(CSNBCol)+CSND^WND(1));

    %% Cutting and bending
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