function [rebarLowCol2Cut,distrRebarNew,barDiamListNew,sepMaxRebarTB,...
    sepMaxRebarLR]=redistRebarColSym3Diam(distrRebarLowCol,nb2,nb3,db3,...
    nbTB2Cut,nbLR2Cut)

    nbTBnew=nb2-nbTB2Cut;
    nbLRnew=nb3-nbLR2Cut;
    nbNew=4+2*nbTBnew+2*nbLRnew;
    
    db1=db3(1);
    db2=db3(2);
    db3=db3(3);
    
    %% Bars - corners (do not change)
    distrRebarNew([1:4]',:)=distrRebarLowCol([1:4]',:);
    
    %% Bars - top and bottom
    originalDistrTop=distrRebarLowCol([5:4+nb2]',:);
    rebarLowTopCol2Cut=zeros(nb2,1);
    originalDistrBot=distrRebarLowCol([4+nb2+1:4+2*nb2]',:);
    rebarLowBotCol2Cut=zeros(nb2,1);
    
    if mod(nb2,2)==0 % if the original number of pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb2-nbTB2Cut;
        newCoordTop=originalDistrTop([nbTB2Cut/2+1:nb2-nbTB2Cut/2]',:);
        newCoordBot=originalDistrBot([nbTB2Cut/2+1:nb2-nbTB2Cut/2]',:);
        
        rebarLowTopCol2Cut([1:nbTB2Cut/2]',:)=1;
        rebarLowBotCol2Cut([1:nbTB2Cut/2]',:)=1;
        rebarLowTopCol2Cut([nb2-nbTB2Cut/2+1:nb2]',:)=1;
        rebarLowBotCol2Cut([nb2-nbTB2Cut/2+1:nb2]',:)=1;
        if nb2==0
            sepMaxRebarTB=abs(2*distrRebarLowCol(1,1));
        else
            if res==0
                sepMaxRebarTB=abs(2*distrRebarLowCol(1,1));
            else
                sepMaxRebarTB=abs(distrRebarLowCol(1,1)-newCoordTop(1,1));
            end
        end
    else
        if mod(nbTB2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb2-nbTB2Cut;
            
            newCoordTop=originalDistrTop;
            newCoordTop([res/2+1:nb2-res/2]',:)=[];
            
            newCoordBot=originalDistrBot;
            newCoordBot([res/2+1:nb2-res/2]',:)=[];
            
            rebarLowTopCol2Cut([res/2+1:nb2-res/2]',:)=1;
            rebarLowBotCol2Cut([res/2+1:nb2-res/2]',:)=1;
            if res>0
                sepMaxRebarTB=abs(newCoordTop(res/2,1)-newCoordTop(res/2+1,1));
            else
                sepMaxRebarTB=abs(2*distrRebarLowCol(1,1));
            end
        else
            newCoordTop=originalDistrTop([nbTB2Cut/2+1:nb2-nbTB2Cut/2]',:);
            newCoordBot=originalDistrBot([nbTB2Cut/2+1:nb2-nbTB2Cut/2]',:);
            
            rebarLowTopCol2Cut([1:nbTB2Cut/2]',:)=1;
            rebarLowBotCol2Cut([1:nbTB2Cut/2]',:)=1;
            rebarLowTopCol2Cut([nb2-nbTB2Cut/2+1:nb2]',:)=1;
            rebarLowBotCol2Cut([nb2-nbTB2Cut/2+1:nb2]',:)=1;
            if nbTB2Cut>0
                sepMaxRebarTB=abs(originalDistrTop(1,1)-newCoordTop(1,1));
            else
                sepMaxRebarTB=abs(distrRebarLowCol(1,1)-distrRebarLowCol(5,1));
            end
        end
    end
    if isempty(newCoordTop)
        newCoordTop = [];
        rebarLowTopCol2Cut=[];
    end
    if isempty(newCoordBot)
        newCoordBot = [];
        rebarLowBotCol2Cut=[];
    end
    distrRebarNew=[distrRebarNew;newCoordTop;newCoordBot];
    
    rebarLowCol2Cut=[[zeros(4,1)];rebarLowTopCol2Cut;rebarLowBotCol2Cut];
    
    %% Bars - sides

    originalDistrLeft=distrRebarLowCol([4+2*nb2+1:4+2*nb2+nb3]',:);
    rebarLowLeftCol2Cut=zeros(nb3,1);
    originalDistrRight=distrRebarLowCol([4+2*nb2+nb3+1:4+2*nb2+2*nb3]',:);
    rebarLowRightCol2Cut=zeros(nb3,1);
    
    if mod(nb3,2)==0 % if the original number of pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb3-nbLR2Cut;
        newCoordLeft=originalDistrLeft([nbLR2Cut/2+1:nb3-nbLR2Cut/2]',:);
        newCoordRight=originalDistrRight([nbLR2Cut/2+1:nb3-nbLR2Cut/2]',:);
        
        rebarLowLeftCol2Cut([1:nbLR2Cut/2]',:)=1;
        rebarLowRightCol2Cut([1:nbLR2Cut/2]',:)=1;
        rebarLowLeftCol2Cut([nb3-nbLR2Cut/2+1:nb3]',:)=1;
        rebarLowRightCol2Cut([nb3-nbLR2Cut/2+1:nb3]',:)=1;
        
        if nb3==0
            sepMaxRebarLR=abs(2*distrRebarLowCol(1,2));
        else
            if res==0
                sepMaxRebarLR=abs(2*distrRebarLowCol(1,2));
            else
                sepMaxRebarLR=abs(originalDistrLeft(1,2)-newCoordLeft(1,2));
            end
        end
    else
        if mod(nbLR2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb3-nbLR2Cut;
            
            newCoordLeft=originalDistrLeft;
            newCoordLeft([res/2+1:nb3-res/2]',:)=[];
            
            newCoordRight=originalDistrRight;
            newCoordRight([res/2+1:nb3-res/2]',:)=[];
            
            rebarLowLeftCol2Cut([res/2+1:nb3-res/2]',:)=1;
            rebarLowRightCol2Cut([res/2+1:nb3-res/2]',:)=1;
            if res>0
                sepMaxRebarLR=abs(newCoordLeft(res/2,2)-newCoordLeft(res/2+1,2));
            else
                sepMaxRebarLR=abs(2*distrRebarLowCol(1,2));
            end
        else
            newCoordLeft=originalDistrLeft([nbLR2Cut/2+1:nb3-nbLR2Cut/2]',:);
            newCoordRight=originalDistrRight([nbLR2Cut/2+1:nb3-nbLR2Cut/2]',:);
            
            rebarLowLeftCol2Cut([1:nbLR2Cut/2]',:)=1;
            rebarLowRightCol2Cut([1:nbLR2Cut/2]',:)=1;
            rebarLowLeftCol2Cut([nb3-nbLR2Cut/2+1:nb3]',:)=1;
            rebarLowRightCol2Cut([nb3-nbLR2Cut/2+1:nb3]',:)=1;
            if nbLR2Cut>0
                sepMaxRebarLR=abs(originalDistrLeft(1,2)-newCoordLeft(1,2));
            else
                sepMaxRebarLR=abs(distrRebarLowCol(1,2)-distrRebarLowCol(4+2*nb2+1,2));
            end
        end
    end
    
    if isempty(newCoordLeft)
        newCoordLeft = [];
        rebarLowLeftCol2Cut=[];
    end
    if isempty(newCoordRight)
        newCoordRight = [];
        rebarLowRightCol2Cut=[];
    end
    distrRebarNew=[distrRebarNew;newCoordLeft;newCoordRight];
    rebarLowCol2Cut=[rebarLowCol2Cut;rebarLowLeftCol2Cut;rebarLowRightCol2Cut];
    
	if size(distrRebarLowCol,1)~=size(rebarLowCol2Cut,1)
		if sum(rebarLowBotCol2Cut)==0
			rebarLowCol2Cut=zeros(size(distrRebarLowCol,1),1);
		else
			difSize=size(distrRebarLowCol,1)-size(rebarLowCol2Cut,1);
			rebarLowCol2CutAux=zeros(difSize,1);
			rebarLowCol2Cut=[rebarLowCol2Cut;rebarLowCol2CutAux];
		end
	end
    %% List of rebar diameter
    % Order is considered, with respect of rebar distribution matrix
    
    barDiamListNew=[repmat(db1,4,1);
                    repmat(db2,2*nbTBnew,1);
                    repmat(db3,2*nbLRnew,1);];

end