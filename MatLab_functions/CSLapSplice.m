function [CS_LapSplice]=CSLapSplice(b,h,NBX,NBY,Split_Sequence,Cc,dvs)

    NSplit_Seq=length(Split_Sequence);
    splitCum=0;
    for i=2:NSplit_Seq
        ncols_Split_bot=Split_Sequence(i-1);
        ncols_Split_top=Split_Sequence(i);
        
        NbXSplitBottomLastCol=NBX(i-1,ncols_Split_bot+1);
        NbXSplitTopFirstCol=NBX(i,1);
        
        NbYSplitBottomLastCol=NBY(i-1,ncols_Split_bot+1);
        NbYSplitTopFirstCol=NBY(i,1);
        
        nb11 = NbXSplitBottomLastCol;
        nb12 = NbYSplitBottomLastCol;
        nb21 = NbXSplitTopFirstCol;
        nb22 = NbYSplitTopFirstCol;
        
        % Cases of rebar distribution
        % Note: the less the better
        k1 = mod(max(nb11,nb21)+1,min(nb11,nb21)+1)/(max(nb11,nb21)+1);
        k2 = mod(max(nb12,nb22)+1,min(nb12,nb22)+1)/(max(nb12,nb22)+1);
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
        CS_LapSplice(1,i-1)=mean([unb1^k1,...
                                 unb2^k2]);
    end
end