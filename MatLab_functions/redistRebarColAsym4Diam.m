function [rebarLowCol2Cut,distrRebarNew,barDiamListNew,sepMaxRebarT,...
    sepMaxRebarB,sepMaxRebarL,sepMaxRebarR]=redistRebarColAsym4Diam...
    (distrRebarLowCol,nb1,nb2,nb3,nb4,d4b,nbT2Cut,nbB2Cut,nbL2Cut,nbR2Cut)
    
    nb=nb1+nb2+nb3+nb4;
    nbTnew=nb1-nbT2Cut;
    nbBnew=nb2-nbB2Cut;
    nbLnew=nb3-nbL2Cut;
    nbRnew=nb4-nbR2Cut;
    nbNew=nbTnew+nbBnew+nbLnew+nbRnew;
    
    db1=d4b(1);
    db2=d4b(2);
    db3=d4b(3);
    db4=d4b(4);
	
	originalDistrTop=distrRebarLowCol([1:nb1]',:);
    originalDistrBot=distrRebarLowCol([nb1+1:nb1+nb2]',:);
    originalDistrLeft=distrRebarLowCol([nb1+nb2+1:nb1+nb2+nb3]',:);
    originalDistrRight=distrRebarLowCol([nb1+nb2+nb3+1:nb]',:);
	
    sepMaxRebarT=abs(originalDistrTop(2,1)-originalDistrTop(1,1));
    sepMaxRebarB=abs(originalDistrBot(2,1)-originalDistrBot(1,1));
	sepMaxRebarL=abs(originalDistrTop(1,2)-originalDistrTop(2,2));
	sepMaxRebarR=abs(originalDistrTop(1,2)-originalDistrTop(2,2));
    %% Bars - top
    originalDistrTop=distrRebarLowCol([1:nb1]',:);
    rebarLowTopCol2Cut=zeros(nb1,1);
    if mod(nb1,2)==0 % if the original number is pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb1-nbT2Cut;
        newCoordTop=[originalDistrTop([1]',:);
                     originalDistrTop([2+nbT2Cut/2:nb1-nbT2Cut/2-1]',:);
                     originalDistrTop([nb1]',:)];
        
        rebarLowTopCol2Cut([2:nbT2Cut/2+1]',:)=1;
        rebarLowTopCol2Cut([nb1-nbT2Cut/2:nb1-1]',:)=1;
        if nb1==2
            sepMaxRebarT=abs(2*originalDistrTop(1,1));
        else
            if res==2
                sepMaxRebarT=abs(2*originalDistrTop(1,1));
            else
                sepMaxRebarT=abs(newCoordTop(1,1)-newCoordTop(2,1));
            end
        end
    else
        if mod(nbT2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb1-nbT2Cut;
            
            newCoordTop=originalDistrTop;
            newCoordTop([res/2+1:nb1-res/2]',:)=[];
            
            rebarLowTopCol2Cut([res/2+1:nb1-res/2]',:)=1;
            if res>2
                sepMaxRebarT=abs(newCoordTop(res/2,1)-newCoordTop(res/2+1,1));
            elseif res==2
                sepMaxRebarT=abs(2*originalDistrTop(1,1));
            end
        else % if the original number of rebars is odd and if the number 
             % of bars to cut is pair, removal is inwards
            newCoordTop=[originalDistrTop([1]',:);
                         originalDistrTop([2+nbT2Cut/2:nb1-nbT2Cut/2-1]',:);
                         originalDistrTop([nb1]',:)];
            
            rebarLowTopCol2Cut([2:nbT2Cut/2+1]',:)=1;
            rebarLowTopCol2Cut([nb1-nbT2Cut/2:nb1-1]',:)=1;
            if nbT2Cut>0
                sepMaxRebarT=abs(newCoordTop(1,1)-newCoordTop(2,1));
            else
                sepMaxRebarT=abs(newCoordTop(1,1)-newCoordTop(2,1));
            end
        end
    end
    if isempty(newCoordTop)
        newCoordTop = [];
        rebarLowTopCol2Cut=[];
    end
    
    %% Bars - Bottom
    originalDistrBot=distrRebarLowCol([nb1+1:nb1+nb2]',:);
    rebarLowBotCol2Cut=zeros(nb2,1);
    
    if mod(nb2,2)==0 % if the original number is pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb2-nbB2Cut;
        newCoordBot=[originalDistrBot([1]',:);
                     originalDistrBot([2+nbB2Cut/2:nb2-nbB2Cut/2-1]',:);
                     originalDistrBot([nb2]',:)];
        
        rebarLowBotCol2Cut([2:nbB2Cut/2+1]',:)=1;
        rebarLowBotCol2Cut([nb2-nbB2Cut/2:nb2-1]',:)=1;
        if nb2==2
            sepMaxRebarB=abs(2*originalDistrBot(1,1));
        else
            if res==2
                sepMaxRebarB=abs(2*originalDistrBot(1,1));
            else
                sepMaxRebarB=abs(newCoordBot(1,1)-newCoordBot(2,1));
            end
        end
        
    else
        if mod(nbB2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb2-nbB2Cut;
            
            newCoordBot=originalDistrBot;
            newCoordBot([res/2+1:nb2-res/2]',:)=[];
            
            rebarLowBotCol2Cut([res/2+1:nb2-res/2]',:)=1;
            if res>2
                sepMaxRebarB=abs(newCoordBot(res/2,1)-newCoordBot(res/2+1,1));
            elseif res==2
                sepMaxRebarB=abs(2*originalDistrBot(1,1));
            end
        else % if the original number of rebars is odd and if the number 
             % of bars to cut is pair, removal is inwards
            newCoordBot=[originalDistrBot([1]',:);
                         originalDistrBot([2+nbB2Cut/2:nb2-nbB2Cut/2-1]',:);
                         originalDistrBot([nb2]',:)];
            
            rebarLowBotCol2Cut([2:nbB2Cut/2+1]',:)=1;
            rebarLowBotCol2Cut([nb2-nbB2Cut/2:nb2-1]',:)=1;
            if nbB2Cut>0
                sepMaxRebarB=abs(newCoordBot(1,1)-newCoordBot(2,1));
            else
                sepMaxRebarB=abs(newCoordBot(1,1)-newCoordBot(2,1));
            end
        end
    end
    if isempty(newCoordBot)
        newCoordBot = [];
        rebarLowBotCol2Cut=[];
    end
    distrRebarNew=[newCoordTop;newCoordBot];
    
    rebarLowCol2Cut=[rebarLowTopCol2Cut;rebarLowBotCol2Cut];
    
    %% Bars - Left
    
    originalDistrLeft=distrRebarLowCol([nb1+nb2+1:nb1+nb2+nb3]',:);
    rebarLowLeftCol2Cut=zeros(nb3,1);
    if mod(nb3,2)==0 % if the original number of pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb3-nbL2Cut;
        newCoordLeft=originalDistrLeft([nbL2Cut/2+1:nb3-nbL2Cut/2]',:);
        
        rebarLowLeftCol2Cut([1:nbL2Cut/2]',:)=1;
        rebarLowLeftCol2Cut([nb3-nbL2Cut/2+1:nb3]',:)=1;
        
        if nb3==0
            sepMaxRebarL=abs(2*distrRebarLowCol(1,2));
        else
            if res==0
                sepMaxRebarL=abs(2*distrRebarLowCol(1,2));
            else
                sepMaxRebarL=abs(originalDistrLeft(1,2)-newCoordLeft(1,2));
            end
        end
    else
        if mod(nbL2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb3-nbL2Cut;
            
            newCoordLeft=originalDistrLeft;
            newCoordLeft([res/2+1:nb3-res/2]',:)=[];
            
            rebarLowLeftCol2Cut([res/2+1:nb3-res/2]',:)=1;
            if res>0
                sepMaxRebarL=abs(newCoordLeft(res/2,2)-newCoordLeft(res/2+1,2));
            else
                sepMaxRebarL=abs(2*distrRebarLowCol(1,2));
            end
        else
            newCoordLeft=originalDistrLeft([nbL2Cut/2+1:nb3-nbL2Cut/2]',:);
            
            rebarLowLeftCol2Cut([1:nbL2Cut/2]',:)=1;
            rebarLowLeftCol2Cut([nb3-nbL2Cut/2+1:nb3]',:)=1;
            if nbL2Cut>0
                sepMaxRebarL=abs(originalDistrLeft(1,2)-newCoordLeft(1,2));
            else
                sepMaxRebarL=abs(distrRebarLowCol(1,2)-distrRebarLowCol(nb1+nb2+1,2));
            end
        end
    end
    
    if isempty(newCoordLeft)
        newCoordLeft = [];
        rebarLowLeftCol2Cut=[];
    end
    
    originalDistrRight=distrRebarLowCol([nb1+nb2+nb3+1:nb]',:);
    rebarLowRightCol2Cut=zeros(nb4,1);
    
    if mod(nb4,2)==0 % if the original number of pair, then the number of
                     % bars to cut is pair as well. The removal of bars is
                     % executed inwards from the outter bars
        res=nb4-nbR2Cut;
        newCoordRight=originalDistrRight([nbR2Cut/2+1:nb4-nbR2Cut/2]',:);
        
        rebarLowRightCol2Cut([1:nbR2Cut/2]',:)=1;
        rebarLowRightCol2Cut([nb4-nbR2Cut/2+1:nb4]',:)=1;
        
        if nb4==0
            sepMaxRebarR=abs(2*distrRebarLowCol(1,2));
        else
            if res==0
                sepMaxRebarR=abs(2*distrRebarLowCol(1,2));
            else
                sepMaxRebarR=abs(originalDistrRight(1,2)-newCoordRight(1,2));
            end
        end
    else
        if mod(nbR2Cut,2)==1 % if the number of bars to cut is impair, 
                              % removal of bars takes place outwards
            res=nb4-nbR2Cut;
            
            newCoordRight=originalDistrRight;
            newCoordRight([res/2+1:nb4-res/2]',:)=[];
            
            rebarLowRightCol2Cut([res/2+1:nb4-res/2]',:)=1;
            if res>0
                sepMaxRebarR=abs(newCoordRight(res/2,2)-newCoordRight(res/2+1,2));
            else
                sepMaxRebarR=abs(2*distrRebarLowCol(1,2));
            end
        else
            newCoordRight=originalDistrRight([nbR2Cut/2+1:nb4-nbR2Cut/2]',:);
            
            rebarLowRightCol2Cut([1:nbR2Cut/2]',:)=1;
            rebarLowRightCol2Cut([nb4-nbR2Cut/2+1:nb4]',:)=1;
            if nbR2Cut>0
                sepMaxRebarR=abs(originalDistrRight(1,2)-newCoordRight(1,2));
            else
                sepMaxRebarR=abs(originalDistrRight(1,2)-distrRebarLowCol(nb1+nb2+nb3+1,2));
            end
        end
    end
    
    if isempty(newCoordRight)
        newCoordRight = [];
        rebarLowRightCol2Cut=[];
    end
    distrRebarNew=[distrRebarNew;newCoordLeft;newCoordRight];
    rebarLowCol2Cut=[rebarLowCol2Cut;rebarLowLeftCol2Cut;rebarLowRightCol2Cut];
    
    %% List of rebar diameter
    % Order is considered, with respect of rebar distribution matrix
    
    barDiamListNew=[repmat(db1,nbTnew,1);
                    repmat(db2,nbBnew,1);
                    repmat(db3,nbLnew,1);
                    repmat(db4,nbRnew,1);];

end