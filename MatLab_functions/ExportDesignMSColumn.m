function ExportDesignMSColumn(directionData,nMSCols,eleMSCols,DimColsCollec,...
    db3MScols,DistrRebarCol,NbCols3,ListRebarDiamCol,RebarLowCol2Cut,nColsCollec,...
   ShearColDesignCollec)

%------------------------------------------------------------------------
% Syntax:
% ExportResultsBeam(directionData,dim_beams_collection,coordEndBeams,...
%   disposition_rebar_beams3sec,nbarbeamsCollection,arrangemetbarbeams)
%
%-------------------------------------------------------------------------
% SYSTEM OF UNITS: Any.
%
%------------------------------------------------------------------------
% PURPOSE: Computes the exportation of the design results of a beam element
%          into a .txt file on a prescribed folder route.
% 
% INPUT:  directionData:            is the folder disc location to save the
%                                   results
%
%         dim_beams_collection:     is the array containing the cross-section
%                                   dimensions data of the beam element
%
%         coordEndBeams:            is the array containing the centroid 
%                                   coordinates of the initial cross-
%                                   section's end of the beam
%
%         disposition_rebar_beams3sec: is the array containing the local 
%                                      rebar coordinates of each of the 
%                                      three critical design cross-sections
%                                      of the beam
%
%         nbarbeamsCollection:      is the total number of rebars of each 
%                                   of the three design cross-sections, both 
%                                   in tension and compression. 
%                                   Size = [1,6] in format:
%
%               [nbarsLeft_{ten},nbarsLeft_{comp},nbarsCenter_{ten},...
%               nbarsCenter_{comp},nbarsRight_{ten},nbarsRight_{comp}]
%
%         arrangemetbarbeams:       is the list of all the rebar types used 
%                                   in the element
%
%------------------------------------------------------------------------
% LAST MODIFIED: L.F.Veduzco    2025-02-05
% Copyright (c)  School of Engineering
%                HKUST
%------------------------------------------------------------------------

%% Max number of columns in all MS - Columns
for i=1:nMSCols
    ncolsMSCol(i)=length(eleMSCols{i});
    nbarsSecMSCol(i)=sum(NbCols3{i});
end
nMaxColsMSCol=max(ncolsMSCol);
elemMSCols=zeros(nMSCols,nMaxColsMSCol);
for i=1:nMSCols
    elemMSCols(i,1:ncolsMSCol(i))=eleMSCols{i};
end
nameFile0='eleMSCols.csv';
fileid00 = [directionData, nameFile0];
writematrix(elemMSCols, fileid00);

nbarMaxMSCols=max(nbarsSecMSCol);

%% Number of rebars per cross-section in all MS-columns
nbarsMSCols=zeros(nMSCols,3*nMaxColsMSCol);
for i=1:nMSCols
    nbarsMSCols(i,1:3*ncolsMSCol(i))=NbCols3{i};
end
nameFile1='nBarColsCollec.csv';
fileid01 = [directionData, nameFile1];
writematrix(nbarsMSCols, fileid01);

%% Dimensions of columns
DimMSCols=zeros(nMSCols,nMaxColsMSCol*3+2);
for i=1:nMSCols
    DimMSCols(i,1:ncolsMSCol(i)*3+2)=DimColsCollec{i};
end
nameFile2='DimColsCollec.csv';
fileid02 = [directionData, nameFile2];
writematrix(DimMSCols, fileid02);

%% Rebar diameter sizes per MS-Column
nameFile3='DiamBarColsCollec.csv';
fileid03 = [directionData, nameFile3];
writematrix(db3MScols, fileid03);

%% Distribution of rebars 
DistrMSCols=zeros(nbarMaxMSCols,2*nMSCols);
ListDiamMSCols=zeros(nbarMaxMSCols,nMSCols);
IDRebar2CutMSCols=zeros(nbarMaxMSCols,nMSCols);
for i=1:nMSCols
    DistrMSCols(1:nbarsSecMSCol(i),(i-1)*2+1:i*2)=DistrRebarCol{i};
    ListDiamMSCols(1:nbarsSecMSCol(i),i)=ListRebarDiamCol{i};
    IDRebar2CutMSCols(1:nbarsSecMSCol(i),i)=RebarLowCol2Cut{i};
end

nameFile4='DistrBarCols.csv';
fileid04=[directionData,nameFile4];
writematrix(DistrMSCols, fileid04);

nameFile5='ListDiamBarCols.csv';
fileid05=[directionData,nameFile5];
writematrix(ListDiamMSCols, fileid05);

nameFile6='nColsCollec.csv';
fileid06=[directionData,nameFile6];
writematrix(nColsCollec, fileid06);

nameFile7='IDRebar2CutCols.csv';
fileid07=[directionData,nameFile7];
writematrix(IDRebar2CutMSCols, fileid07);

%% Shear reinforcement
shearMSCols=zeros(nMSCols,5*nMaxColsMSCol);
for i=1:nMSCols
    shearMSCols(i,1:5*ncolsMSCol(i))=ShearColDesignCollec{i};
end
nameFile8='ShearColsDesign.csv';
fileid08=[directionData,nameFile8];
writematrix(shearMSCols, fileid08);

