function switchPython(pythonExe)
%SWITCHPYTHON  Safely switch MATLAB's Python interpreter
%   switchPython('/full/path/to/python')
%
%   Terminates the current interpreter (if any) and loads the new one.
%   Call this before any py.* statements that need the new environment.

    current = pyenv;
    
    % Already using the desired interpreter → do nothing
    if ~isempty(current.Executable) && strcmp(current.Executable, pythonExe)
        fprintf('Already using: %s\n', pythonExe);
        return
    end
    
    % Terminate current interpreter if it is loaded
    if strcmp(current.Status, 'Loaded')
        fprintf('Terminating current Python...\n');
        terminate(pyenv);
    end
    
    % Load the new one
    pyenv('Version', pythonExe, 'ExecutionMode', 'OutOfProcess');
    fprintf('Switched to: %s\n', pythonExe);
end
%% NOTES:
%{
%% To call HAN/XGBoost
switchPython('/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/PhD_Research/i3CE/XGBoost_TestMac/pythonProject1/xgboost_env/bin/python');
% ... now call predictHAN1 / OptimDesignMSColPRCSym3DiamGNN

%% To call agents
switchPython('/Users/lfvm94/Library/CloudStorage/OneDrive-HKUSTConnect/PhD/RL/ELEC6910J_hw1/FrozenLake/venv/bin/python');
% ... now call OptimDesignMSColPRCSym3DiamAgent
%}