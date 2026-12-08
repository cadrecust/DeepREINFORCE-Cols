clc; clear;
% Paths to your SAP2000 installation
ProgramPath = 'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000.exe';
APIDLL_Path = 'C:\Program Files\Computers and Structures\SAP2000 22\SAP2000v1.dll';

% 1. Tell the toolbox which app and version to use
SM.App('sap');
SM.Ver('22');

% 2. Create the SAP2000 object (this is where it likely fails)
try
    disp('Attempting to create SAP2000 object...');
    [Sobj] = SM.Helper.CreateObject(ProgramPath, APIDLL_Path);
    disp('SAP2000 object created successfully.');
catch ME
    disp('Error creating SAP2000 object:');
    disp(ME.message);
end

% 3. Create the SapModel object (this is the next step that might fail)
try
    disp('Attempting to create SapModel object...');
    [Smdl] = SM.SapModel();
    disp('SapModel object created successfully.');
catch ME
    disp('Error creating SapModel object:');
    disp(ME.message);
end

% Start the application
SM.ApplicationStart;

% 5. Now do your work (open file, run analysis, extract results, etc.)
% ret = SM.File.OpenFile(Model_Path);

% 4. Close if it somehow started
SM.ApplicationExit(false);