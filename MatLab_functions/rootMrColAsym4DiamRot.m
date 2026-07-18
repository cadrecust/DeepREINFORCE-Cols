function [root]=rootMrColAsym4DiamRot(c1,c2,fr,Es,h,b,fcu,...
        ea,nb1,nb2,nb3,nb4,db1,db2,db3,db4,distrRebar,RotCornerSec,gamma)

%------------------------------------------------------------------------
% Syntax:
% [raiz]=bisectionMrVarAsymRot(cUno,cDos,fr,E,h,b,fdpc,beta,...
%       ea,nv,number_rebars_sup,number_rebars_inf,number_rebars_izq,...
%       number_rebars_der,varDisponibles,op1,op2,op3,op4,...
%       disposicion_varillado,cp,RotCornerSec,gamma)
%
%-------------------------------------------------------------------------
% SYSTEM OF UNITS: Any.
%
%------------------------------------------------------------------------
% PURPOSE: To determine the neutral axis depth, axial and bending resistance
% from the interaction diagram of a rotated reinforced concrete column 
% cross-section with asymmetric reinforcement, for each for its points 
% with the aid of the bisection root method.
% 
% OUTPUT: root:                 is a vector containing the neutral axis 
%                               depth, axial resistant force and bending 
%                               resistance of a reinforced column cross
%                               section as [c,FR,MR] (neutral axis depth, 
%                               resisting axial forces and resisting moment)
%
% INPUT:  cUno,cDos:            are the initial values of the neutral axis
%                               to commence iterations
%
%         fr:                   is the axial force resistance corresponding
%                               to the bending moment resistance for which
%                               the equilibrium condition sum F=0 is 
%                               established to extract its corresponding 
%                               bending moment resistance and neutral axis
%                               depth from the interaction diagram. For
%                               columns, the value of this variable may go
%                               from the max resistance in compression of
%                               the cross-section (poc) to the max
%                               resistance in tension (pot)
%
%         E:                    Elasticity modulus of steel
%
%         b,h:                  cross-section dimensions
%
%         fdpc:                 is the f'c reduced with the factor 0.85 
%                               according to code
%
%         beta1:                 is determined as stablished by code 
%                               (see Documentation)
%
%         ea:                   is the approximation error to terminate the
%                               root bisection method
%
%         nv:                   is the number of rebars to be placed over
%                               the cross-section
%
%         number_rebars_sup,
%         number_rebars_inf,
%         number_rebars_left,
%         number_rebars_right:  are the number of rebars to be placed for 
%                               each of the cross-section boundaries
%
%         dispositionRebar:     are the local coordinates of rebars over 
%                               the rotated cross-section
%
%         rebarAvailable:       data base of commercial available rebars. 
%                               An array of size n# x 2 by default; in 
%                               format:
%                               [eight-of-an-inch, diam]
%
%         op1,op2,op3,op4:      eight-of-an-inch rebar to be placed for 
%                               each of the four boundaries of the 
%                               cross-section (upper boundary, lower 
%                               boundary, left boundary and right boundary)
%
%         cp:                   Plastic Center location for each axis
%                               direction of the rotated column 
%                               cross-section
%
%         RotCornerSec:         are the coordinates of each of the four
%                               corners of the rotated cross-section
%
%         gamma:                is the angle of rotation of the
%                               column cross-section
%
%------------------------------------------------------------------------
% LAST MODIFIED: L.F.Veduzco    2023-02-05
% Copyright (c)  Faculty of Engineering
%                Autonomous University of Queretaro, Mexico
%------------------------------------------------------------------------

depthRotCP=max(RotCornerSec(:,2));

fy=Es*0.00217;
listRebarDiam=[repmat(db1,nb1,1);
               repmat(db2,nb2,1);
               repmat(db3,nb3,1);
               repmat(db4,nb4,1)];

%%%%%%%%%%%%%%%%%%%%%% f(l) %%%%%%%%%%%%%%%%%%%%%%%
[Mr1,Fr1]=strElasBars1RecBlockColRot(c1,fcu,h,b,fy,Es,distrRebar,...
    listRebarDiam,RotCornerSec,depthRotCP,gamma);
root1=fr-Fr1;

%%%%%%%%%%%%%%%%%%%%%% f(u) %%%%%%%%%%%%%%%%%%%%%%% 
[Mr2,Fr2]=strElasBars1RecBlockColRot(c2,fcu,h,b,fy,Es,distrRebar,...
    listRebarDiam,RotCornerSec,depthRotCP,gamma);
root2=fr-Fr2;

%%%%%%%%%%%%%%%%%%%%%% f(xr) %%%%%%%%%%%%%%%%%%%%%%
c=max([1e-3,c2-(root2*(c1-c2)/(root1-root2))]);

[Mr,Fr]=strElasBars1RecBlockColRot(c,fcu,h,b,fy,Es,distrRebar,...
    listRebarDiam,RotCornerSec,depthRotCP,gamma);
rootc=fr-Fr;

%%%%%%%%%%%%%%%%%%% begin loop %%%%%%%%%%%%%%%%%%%%
it1=0;
it2=0;

cu=c2;
es=abs((c-cu)/c);
while(es>ea)
    if any([it1==100,it2==100])
        break;
    end
    if((root1*rootc)<0)
        c2=c;
        [Mr2,Fr2]=strElasBars1RecBlockColRot(c2,fcu,h,b,fy,Es,distrRebar,...
            listRebarDiam,RotCornerSec,depthRotCP,gamma);
        
        root2=fr-Fr2;
        it1=it1+1;
    elseif((root1*rootc)>0)
        c1=c;
        [Mr1,Fr1]=strElasBars1RecBlockColRot(c1,fcu,h,b,fy,Es,distrRebar,...
            listRebarDiam,RotCornerSec,depthRotCP,gamma);
        
        root1=fr-Fr1;
        it2=it2+1;
    end
    cu=c;
    c=max([1e-3,c2-(root2*(c1-c2)/(root1-root2))]);
    
    [Mr,Fr]=strElasBars1RecBlockColRot(c,fcu,h,b,fy,Es,distrRebar,...
        listRebarDiam,RotCornerSec,depthRotCP,gamma);
    
    rootc=fr-Fr;

    es=abs((c-cu)/c);
end
root=[c,Fr,Mr];   