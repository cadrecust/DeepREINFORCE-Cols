function [CS_Nb_MSColHeight]=CSRebarNbDistrMSColSeq(NBX,NBY,Split_Sequence)

    NSplit_Seq=length(Split_Sequence);
    for i=2:NSplit_Seq
        ncols_Split_bot=Split_Sequence(i-1);
        ncols_Split_top=Split_Sequence(i);
        
        NbXSplitBottomLastCol=NBX(i-1,ncols_Split_bot+1);
        NbXSplitTopFirstCol=NBX(i,1);
        
        NbYSplitBottomLastCol=NBY(i-1,ncols_Split_bot+1);
        NbYSplitTopFirstCol=NBY(i,1);
        
        nb1x = NbXSplitBottomLastCol;
        nb1y = NbYSplitBottomLastCol;
        nb2x = NbXSplitTopFirstCol;
        nb2y = NbYSplitTopFirstCol;
        
        if nb1x<nb2x
            unb1=1-(nb2x-nb1x)/nb2x;
        else
            unb1=1;
        end
        if nb1y<nb2y
            unb2=1-(nb2y-nb1y)/nb2y;
        else
            unb2=1;
        end
        CS_Nb_MSColHeight(1,i-1)=mean([unb1,unb2]);
    end
end