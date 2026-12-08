
clc
clear all

%% Geometry
b=[250]; % cross-section width
h=[400]; % cross-section height
HCols=[3000];

Ccy=50; % concrete cover on vertical direction
Ccx=50; 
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
loadConditions(1,:,1)=[1 -1250e3 104e6 40e6]; % [nload, Pu, Mx, My] Col 2

%% Rebar distribution
nb1=2;
nb2=2;
nb3=1;
nb4=2;

nbv=[nb1,nb2,nb3,nb4];

nb=sum(nbv);

idxdb1=1;
idxdb2=2;
idxdb3=5;
idxdb4=2;

db1=rebarAvailable(idxdb1,2);
db2=rebarAvailable(idxdb2,2);
db3=rebarAvailable(idxdb3,2);
db4=rebarAvailable(idxdb4,2);
db4v=[db1,db2,db3,db4];

[distrRebarCols,ListDiamCols,sephor1,sephor2,sepver1,sepver2]=...
  distrRebarAsym4Cols(b(1),h(1),[Ccx,Ccy],nb1,nb2,nb3,nb4,db4v(1),db4v(2),...
  db4v(3),db4v(4),dvs);

[tabEff,iloadmax,maxLoadCondition,maxgamma,DiagramsCols,...
rotdispositionRebar,rotSection,NeutrAxCols]=multiDiagAxisColRecAsym4Diam...
(b,h,loadConditions(:,:,1),db4v,180,fy,fcu,Es,nb1,nb2,nb3,nb4,...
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
               
PlotUniAxRecSecRebarCols(rotSection,transMaxLoadCondition,DiagramsCols,...
                    rotdispositionRebar,b,h,ListDiamCols,Maxgamma,1,1)
                
%[supX,supY,supZ]=InteracSurfColRec4Diam(b,h,...
%db4v,80,fy,fcu,Es,nb1,nb2,nb3,nb4,distrRebarCols);
% --------------------------------- End ----------------------------------