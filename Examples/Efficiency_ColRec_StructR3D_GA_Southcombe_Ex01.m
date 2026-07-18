
clc
clear all

%% Geometry
b=[300]; % cross-section width
h=[400]; % cross-section height
HCols=[3000];

Ccy=50; % concrete cover on vertical direction
Ccx=50; 
Ccxy=[Ccx,Ccy];
d=h-Ccy; % effective cross-section height

fcu=[30];
dvs=10;
bp=b-2*Ccx-2*dvs;
hp=h-2*Ccy-2*dvs;

Es=200e3;
rebarAvailable=[4 12;
                5 16;
                6 20;
                7 25;
                8 32;
                9 40
                10 50]; % mm^2

pmin=0.008;
pmax=0.04;

fy=500;
ws=7.85e-6;

%% Loads
loadConditions(1,:,1)=[1 -950e3 95e6 65e6]; % [nload, Pu, Mx, My] Col 2

%% Rebar distribution
nb1=4;
nb2=0;
nb3=2;

nbv=[nb1,2*nb2,2*nb3];
nb=sum(nbv);
idxdb1=2;
idxdb2=2;
idxdb3=2;

db1=rebarAvailable(idxdb1,2);
db2=rebarAvailable(idxdb2,2);
db3=rebarAvailable(idxdb3,2);
db3v=[db1,db2,db3];

bprima=b-2*Ccxy(1)-2*dvs;
hprima=h-2*Ccxy(2)-2*dvs;

%% Rebar coordinates over cross-section
distrRebarCols=zeros(nb,2);

%% Bars - corners

xl1=linspace(-0.5*bprima,0.5*bprima,2);
distrRebarCols(1:2,1)=xl1';
distrRebarCols(1:2,2)=0.5*hprima-0.5*db1;

distrRebarCols(3:4,1)=xl1';
distrRebarCols(3:4,2)=-0.5*hprima+0.5*db1;

%% Sides (Left - right)
sepMinY=sepMinMaxColsHK13(db1,20);

distrRebarCols(5,2)=0.5*hprima-0.5*db1 - sepMinY;
distrRebarCols(5,1)=-0.5*bprima;

distrRebarCols(6,2)=-0.5*hprima+0.5*db1 + sepMinY;
distrRebarCols(6,1)=-0.5*bprima;

distrRebarCols(7,2)=0.5*hprima-0.5*db1 - sepMinY;
distrRebarCols(7,1)=0.5*bprima;

distrRebarCols(8,2)=-0.5*hprima+0.5*db1 + sepMinY;
distrRebarCols(8,1)=0.5*bprima;

ListDiamCols(1:4,1)=db1;
ListDiamCols(4+1:4+2*nb2,1)=db2;
ListDiamCols(4+2*nb2+1:nb,1)=db3;

%% Structural resistance
[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramsCols,...
rotdispositionRebar,rotSection,NeutrAxCols]=multiDiagAxisColRecSym3Diam...
(b,h,loadConditions(:,:,1),db3v,180,fy,fcu,Es,nb1,nb2,nb3,...
distrRebarCols);

Pu=loadConditions(iloadmax,2,1);
Mux=loadConditions(iloadmax,3,1);
Muy=loadConditions(iloadmax,4,1);
alpha=rad2deg(atan(Mux/Muy));

if Muy<=0 && Mux>=0 || Muy<=0 && Mux<=0
    Maxgamma=(90-alpha)+180;
elseif Muy>=0 && Mux<=0 || Muy>=0 && Mux>=0
    Maxgamma=90-alpha; % This is the angle for the section to be rotated at
                       % so that the resultant moment of Mx and My is now Mx'
end
Mxy=sqrt(Mux^2+Muy^2);
transMaxLoadCondition=[1 Pu Mxy];
CoordCorners=[0.5*b 0.5*h;
                 0.5*b -0.5*h;
                 -0.5*b -0.5*h;
                 -0.5*b 0.5*h];
PlotUniAxRecSecRebarCols(CoordCorners,transMaxLoadCondition,DiagramsCols,...
                    distrRebarCols,b,h,ListDiamCols,Maxgamma,1,1)
                
%[supX,supY,supZ]=InteracSurfColRec4Diam(b,h,...
%db4v,80,fy,fcu,Es,nb1,nb2,nb3,nb4,distrRebarCols);
% --------------------------------- End ----------------------------------