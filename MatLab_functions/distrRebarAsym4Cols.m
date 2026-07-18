function [dispositionRebar,barDiamList,sephor1,sephor2,sepver1,sepver2,...
    sepMaxHor,sepMaxVer]=distrRebarAsym4Cols(b,h,rec,nb1,nb2,nb3,nb4,db1,...
    db2,db3,db4,dvs)

dbMax=max([db1,db2,db3,db4]);
bprima=b-2*rec(1)-2*dvs-dbMax;
hprima=h-2*rec(2)-2*dvs-dbMax;

nb=nb1+nb2+nb3+nb4;
dispositionRebar=zeros(nb,2);

%% Bars - Top/Bottom
sephor1=round((bprima)/(nb1-1),1);
sephor2=round((bprima)/(nb2-1),1);
sepMaxHor=min([sephor1,sephor2]);

if all([mod(nb1,2)==0,mod(nb2,2)==0])
    if nb1>nb2
        % Top
        xl1=linspace(-0.5*bprima,0.5*bprima,nb1);
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        
        for i=1:nb2/2
            xl21(1, i) = -0.5 * bprima + (i-1) * sephor1;
            xl22(1, i) = 0.5 * bprima - (i-1) * sephor1;
        end
        % Bottom
        xl2=[xl21,fliplr(xl22)];
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;

        sepMaxHor=abs(xl2(1,nb2/2) - xl2(1,nb2/2+1));
    elseif nb1<nb2
        % Bottom
        xl2=linspace(-0.5*bprima,0.5*bprima,nb2);
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;

        % Top
        for i=1:nb1/2
            xl11(1, i) = -0.5 * bprima + (i-1) * sephor2;
            xl12(1, i) = 0.5 * bprima - (i-1) * sephor2;
        end
        xl1=[xl11,fliplr(xl12)];
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;

        sepMaxHor=abs(xl1(1,nb1/2) - xl1(1,nb1/2+1));
    elseif nb1 == nb2
        % Top
        xl1=linspace(-0.5*bprima,0.5*bprima,nb1);
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        
        % Bottom
        xl2=linspace(-0.5*bprima,0.5*bprima,nb2);
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;

        sepMaxHor=sephor2;
    end
elseif all([mod(nb1,2)>0,mod(nb2,2)==0])
    if nb1>nb2
        % Top
        xl1=linspace(-0.5*bprima,0.5*bprima,nb1);
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        
        if mod(sephor2,sephor1)==0
            for i=1:nb2/2
                xl21(1, i) = -0.5 * bprima + (i-1) * sephor2;
                xl22(1, i) = 0.5 * bprima - (i-1) * sephor2;
            end
        else
            for i=1:nb2/2
                xl21(1, i) = -0.5 * bprima + (i-1) * sephor1;
                xl22(1, i) = 0.5 * bprima - (i-1) * sephor1;
            end
        end
        % Bottom
        xl2=[xl21,fliplr(xl22)];
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;
        
        sepMaxHor=abs(xl2(1,nb2/2) - xl2(1,nb2/2+1));
    end
elseif all([mod(nb1,2)==0,mod(nb2,2)>0])
    if nb1<nb2
        % Bottom
        xl2=linspace(-0.5*bprima,0.5*bprima,nb2);
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;
        if mod(sephor1,sephor2)==0
            for i=1:nb1/2
                xl21(1, i) = -0.5 * bprima + (i-1) * sephor1;
                xl22(1, i) = 0.5 * bprima - (i-1) * sephor1;
            end
        else

            for i=1:nb1/2
                xl21(1, i) = -0.5 * bprima + (i-1) * sephor2;
                xl22(1, i) = 0.5 * bprima - (i-1) * sephor2;
            end
        end
        % Top
        xl1=[xl21,fliplr(xl22)];
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        
        sepMaxHor=abs(xl1(1,nb1/2) - xl1(1,nb1/2+1));
    end
elseif all([mod(nb1,2)>0,mod(nb2,2)>0])
    if nb1<=nb2
        % Bottom
        xl2=linspace(-0.5*bprima,0.5*bprima,nb2);
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;
        if nb1>1
            
            if mod(sephor1,sephor2)==0
                for i=1:(nb1-1)/2
                    xl21(1, i) = -0.5 * bprima + (i-1) * sephor1;
                    xl22(1, i) = 0.5 * bprima - (i-1) * sephor1;
                end
            else
                for i=1:(nb1-1)/2
                    xl21(1, i) = -0.5 * bprima + (i-1) * sephor2;
                    xl22(1, i) = 0.5 * bprima - (i-1) * sephor2;
                end
            end
            % Top
            xl1=[xl21,0,fliplr(xl22)];
            sepMaxHor=abs(xl1(1,(nb1-1)/2) - xl1(1,(nb1-1)/2+1));
        else
            % Top
            xl1=[0];
            sepMaxHor=sephor1;
        end
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        
        
    elseif nb1>nb2
        % Top
        xl1=linspace(-0.5*bprima,0.5*bprima,nb1);
        dispositionRebar(1:nb1,1)=xl1';
        dispositionRebar(1:nb1,2)=0.5*hprima;
        if nb2>1
            
            if mod(sephor2,sephor1)==0
                for i=1:(nb2-1)/2
                    xl21(1, i) = -0.5 * bprima + (i-1) * sephor2;
                    xl22(1, i) = 0.5 * bprima - (i-1) * sephor2;
                end
            else
                for i=1:(nb2-1)/2
                    xl21(1, i) = -0.5 * bprima + (i-1) * sephor1;
                    xl22(1, i) = 0.5 * bprima - (i-1) * sephor1;
                end
            end
            % Bottom
            xl2=[xl21,0,fliplr(xl22)];
        
            sepMaxHor=abs(xl2(1,(nb2-1)/2) - xl2(1,(nb2-1)/2+1));
        else
            % Bottom
            xl2=[0];
            sepMaxHor=sephor2;
        end
        dispositionRebar(nb1+1:nb1+nb2,1)=xl2';
        dispositionRebar(nb1+1:nb1+nb2,2)=-0.5*hprima;
    end
end

sepver1=round((hprima)/(2+nb3-1),1);
sepver2=round((hprima)/(2+nb4-1),1);
sepMaxVer=min([sepver1,sepver2]);

%% Bars - Left/Right
if any([nb3>0,nb4>0])
    if all([mod(nb3,2)==0,mod(nb4,2)==0])
        if nb3>nb4 % Left rebar governs
            % Left
            yl1=linspace(-0.5*hprima+sepver1,0.5*hprima-sepver1,nb3);
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;
            if nb4>0
                for i=1:nb4/2
                    yl21(1, i) = -0.5 * hprima + sepver1 + (i-1) * sepver1;
                    yl22(1, i) = 0.5 * hprima - sepver1- (i-1) * sepver1;
                end
                
                % Right
                yl2 = [yl21,fliplr(yl22)];
                dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
                dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            
                sepMaxVer=abs(yl2(1,nb4/2) - yl2(1,nb4/2+1));
            else
                sepMaxVer=sepver1;
                
            end
        elseif nb3<nb4 % Right rebar governs
            % Right
            yl2=linspace(-0.5*hprima+sepver2,0.5*hprima-sepver2,nb4);
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            if nb3>0
            % Left
                for i=1:nb3/2
                    yl21(1, i) = -0.5 * hprima + sepver2 + (i-1) * sepver2;
                    yl22(1, i) = 0.5 * hprima - sepver2- (i-1) * sepver2;
                end
                yl1 = [yl21,fliplr(yl22)];
                dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
                dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;
            
                sepMaxVer=abs(yl1(1,nb3/2) - yl1(1,nb3/2+1));
            else
                sepMaxVer=sepver2;
            end
        elseif nb3 == nb4
            % Left
            yl1=linspace(-0.5*hprima+sepver1,0.5*hprima-sepver1,nb3);
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;

            % Right
            yl2=linspace(-0.5*hprima+sepver2,0.5*hprima-sepver2,nb4);
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            
            sepMaxVer=sepver2;
        end

    elseif all([mod(nb3,2)>0,mod(nb4,2)==0])
        if nb3>nb4
            % Left
            yl1=linspace(-0.5*hprima+sepver1,0.5*hprima-sepver1,nb3);
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;
            
            if nb4>0
                if mod(sepver2,sepver1)==0
                    for i=1:nb4/2
                        yl21(1, i) = -0.5 * hprima + sepver2 + (i-1) * sepver2;
                        yl22(1, i) = 0.5 * hprima - sepver2- (i-1) * sepver2;
                    end
                else
                    for i=1:nb4/2
                        yl21(1, i) = -0.5 * hprima + sepver1 + (i-1) * sepver1;
                        yl22(1, i) = 0.5 * hprima - sepver1- (i-1) * sepver1;
                    end
                end
                % Right
                yl2 = [yl21,fliplr(yl22)];
                dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
                dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            
                sepMaxVer=abs(yl2(1,nb4/2) - yl2(1,nb4/2+1));
            else
                sepMaxVer=sepver1;
            end
        end
    elseif all([mod(nb3,2)==0,mod(nb4,2)>0])
        if nb3<nb4
            % Right
            yl2=linspace(-0.5*hprima+sepver2,0.5*hprima-sepver2,nb4);
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            if nb3>0
                % Left
                
                if mod(sepver1,sepver2)==0
                    for i=1:nb3/2
                        yl21(1, i) = -0.5 * hprima + sepver1 + (i-1) * sepver1;
                        yl22(1, i) = 0.5 * hprima - sepver1- (i-1) * sepver1;
                    end
                else
                    for i=1:nb3/2
                        yl21(1, i) = -0.5 * hprima + sepver2 + (i-1) * sepver2;
                        yl22(1, i) = 0.5 * hprima - sepver2- (i-1) * sepver2;
                    end
                end
                yl1 = [yl21,fliplr(yl22)];
                dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
                dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;
            
                sepMaxVer=abs(yl1(1,nb3/2) - yl1(1,nb3/2+1));
            else
                sepMaxVer=sepver2;
            end
        end
    elseif all([mod(nb3,2)>0,mod(nb4,2)>0])
        if nb3>=nb4
            % Left
            yl1=linspace(-0.5*hprima+sepver1,0.5*hprima-sepver1,nb3);
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;
            
            if nb4>1
                if mod(sepver2,sepver1)==0
                    for i=1:(nb4-1)/2
                        yl21(1, i) = -0.5 * hprima + sepver2 + (i-1) * sepver2;
                        yl22(1, i) = 0.5 * hprima - sepver2- (i-1) * sepver2;
                    end
                else
                    for i=1:(nb4-1)/2
                        yl21(1, i) = -0.5 * hprima + sepver1 + (i-1) * sepver1;
                        yl22(1, i) = 0.5 * hprima - sepver1- (i-1) * sepver1;
                    end
                end
                % Right
                yl2 = [yl21,0,fliplr(yl22)];
                sepMaxVer=abs(yl2(1,(nb4-1)/2) - yl2(1,(nb4-1)/2+1));
            else
                % Right
                yl2 = [0];
                sepMaxVer=sepver2;
            end
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;

            
        elseif nb3<nb4
            % Right
            yl2=linspace(-0.5*hprima+sepver2,0.5*hprima-sepver2,nb4);
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,2)=yl2';
            dispositionRebar(nb1+nb2+nb3+1:nb1+nb2+nb3+nb4,1)=0.5*bprima;
            
            % Left
            if nb3>1
                if mod(sepver1,sepver2)==0
                    for i=1:(nb3-1)/2
                        yl21(1, i) = -0.5 * hprima + sepver1 + (i-1) * sepver1;
                        yl22(1, i) = 0.5 * hprima - sepver1- (i-1) * sepver1;
                    end
                else
                    for i=1:(nb3-1)/2
                        yl21(1, i) = -0.5 * hprima + sepver2 + (i-1) * sepver2;
                        yl22(1, i) = 0.5 * hprima - sepver2- (i-1) * sepver2;
                    end
                end
                yl1 = [yl21,0,fliplr(yl22)];
                sepMaxVer=abs(yl1(1,(nb3-1)/2) - yl1(1,(nb3-1)/2+1));
            else
                yl1 = [0];
                sepMaxVer=sepver1;
            end
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,2)=yl1';
            dispositionRebar(nb1+nb2+1:nb1+nb2+nb3,1)=-0.5*bprima;

        end
    end
end

%% List of rebar diameter
% Order is considered, with respect of rebar distribution matrix
barDiamList(1:nb1,1)=db1;
barDiamList(nb1+1:nb1+nb2,1)=db2;
barDiamList(nb1+nb2+1:nb1+nb2+nb3,1)=db3;
barDiamList(nb1+nb2+nb3+1:nb,1)=db4;
