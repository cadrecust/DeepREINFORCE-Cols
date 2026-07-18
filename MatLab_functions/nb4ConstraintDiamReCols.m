function isFeasible=nb4ConstraintDiamReCols(nb4)
    
    %% Rebar distribution - Constraint 1
    if all([mod(nb4(1),2)==0,mod(nb4(2),2)==0])
        isFeasible1=true;
    elseif all([mod(nb4(1),2)>0,mod(nb4(2),2)>0])
        isFeasible1=true;
    elseif all([mod(nb4(1),2)==0,mod(nb4(2),2)>0,nb4(1)<nb4(2)])
        isFeasible1=true;
    elseif all([mod(nb4(1),2)>0,mod(nb4(2),2)==0,nb4(1)>nb4(2)])
        isFeasible1=true;
    else
        isFeasible1=false;
    end
    if all([mod(nb4(3),2)==0,mod(nb4(4),2)==0])
        isFeasible2=true;
    elseif all([mod(nb4(3),2)>0,mod(nb4(4),2)>0])
        isFeasible2=true;
    elseif all([mod(nb4(3),2)==0,mod(nb4(4),2)>0,nb4(3)<nb4(4)])
        isFeasible2=true;
    elseif all([mod(nb4(3),2)>0,mod(nb4(4),2)==0,nb4(3)>nb4(4)])
        isFeasible2=true;
    else
        isFeasible2=false;
    end
    
    %% Rebar distribution - Constraint 2
    if all([nb4(1)>=nb4(2),nb4(1)<=3*nb4(2)])
        isFeasible3=true;
    elseif all([nb4(1)<=nb4(2),3*nb4(1)>=nb4(2)])
        isFeasible3=true;
    else
        isFeasible3=false;
    end
    
    if nb4(3)>=5
        if all([nb4(3)>=nb4(4),nb4(3)<=5*nb4(4)])
            isFeasible4=true;
        else
            isFeasible4=false;
        end
    else
        isFeasible4=true;
        
    end
    
    if nb4(4)>=5
        if all([nb4(3)<=nb4(4),5*nb4(3)>=nb4(4)])
            isFeasible5=true;
        else
            isFeasible5=false;
        end
    else
        isFeasible5=true;
        
    end
    
    if all([isFeasible1,isFeasible2,isFeasible3,isFeasible4,isFeasible5])
        isFeasible=true;
    else
        isFeasible=false;
    end
end