% After loading your trained MLP
load('MLP/MLP_As_N_10000.mat');   % contains 'parameters'

% Extract plain double arrays
W1 = extractdata(parameters.Embedding1.Weights);
b1 = extractdata(parameters.Embedding1.b);
W2 = extractdata(parameters.Embedding2.Weights);
b2 = extractdata(parameters.Embedding2.b);
W3 = extractdata(parameters.Decoder1.Weights);
b3 = extractdata(parameters.Decoder1.b);

% Save as plain .mat (or use -v7.3 if preferred)
save('MLP_As_weights_plain.mat', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3');
disp(size(W1)); disp(size(b1));
disp(size(W2)); disp(size(b2));
disp(size(W3)); disp(size(b3));