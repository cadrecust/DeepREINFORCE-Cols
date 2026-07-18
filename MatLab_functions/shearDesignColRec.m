function [lo,l1,so,s1,dvs]=shearDesignColRec(b,h,N,db3,Mmax1,Mmax2,Hc,Hcp,fcu)

Ag=b*h;
max1=max([b,h]);
x85Mmax=Hc/(Mmax1+Mmax2)*0.15*Mmax1;
max2=max([x85Mmax,1/6*Hcp]);

if all([0<N/(Ag*fcu),N/(Ag*fcu)<=0.1])
    lo=max([max1,max2]);
elseif all([0.1<N/(Ag*fcu),N/(Ag*fcu)<=0.3])
    lo=max([1.5*max1,max2]);
elseif all([0.3<N/(Ag*fcu),N/(Ag*fcu)<=0.6])
    lo=max([2*max1,max2]);
end

l1=Hcp-2*lo;
so=min([150,8*min(db3)]);
s1=min([12*min(db3),min([b,h])]);

dvs=floor(max([10,1/4*max(db3)]));


