function [usedLengthStock,wasteLengthStock,numStocksUsed]=rebarCuttingWaste...
                                            (stock_length,lengths,demands)

% Setup
num_rebar_lengths = length(lengths);
max_stock_bars = sum(demands) + 1 ;  % Upper bound on stocks needed (+1) 
num_x_vars = max_stock_bars * num_rebar_lengths ;
num_y_vars = max_stock_bars ;
total_vars = num_x_vars + num_y_vars ;

% Objective: minimize sum y_s
f = zeros(total_vars, 1);
f(num_x_vars + 1 : end) = 1;

% Constraints
% 1. Demand constraints: for each item i, sum_s x_{s,i} >= demands(i)
%    -> -sum_s x_{s,i} <= -demands(i)
num_demand_cons = num_rebar_lengths;
A_demand = zeros(num_demand_cons, total_vars);
b_demand = -demands';
for i = 1:num_rebar_lengths
    for s = 1:max_stock_bars
        var_idx = (s-1) * num_rebar_lengths + i;
        A_demand(i, var_idx) = -1;
    end
end

% 2. Capacity constraints: for each s, sum_i lengths(i) * x_{s,i} <= stock_length * y_s
%    -> sum_i lengths(i) * x_{s,i} - stock_length * y_s <= 0
num_capacity_cons = max_stock_bars;
A_capacity = zeros(num_capacity_cons, total_vars);
b_capacity = zeros(num_capacity_cons, 1);
for s = 1:max_stock_bars
    y_idx = num_x_vars + s;
    A_capacity(s, y_idx) = -stock_length;
    for i = 1:num_rebar_lengths
        var_idx = (s-1) * num_rebar_lengths + i;
        A_capacity(s, var_idx) = lengths(i);
    end
end

% Combine all inequalities
A = [A_demand; A_capacity];
b = [b_demand; b_capacity];

% Bounds: x >= 0 integer, y binary (0 or 1 integer)
lb = zeros(total_vars, 1);
ub = inf(total_vars, 1);
ub(num_x_vars + 1 : end) = 1;
intcon = 1:total_vars;  % All variables integer

% Solve
options = optimoptions('intlinprog', 'Display', 'off');
xopt = intlinprog(f, intcon, A, b, [], [], lb, ub, [], options);

% Results
y_values = xopt(num_x_vars + 1 : end);
numStocksUsed = sum(y_values);
total_required = sum(demands .* lengths);
total_purchased = numStocksUsed * stock_length;
waste = total_purchased - total_required;
waste_pct = (waste / total_purchased) * 100;

usedLengthStock=[];
wasteLengthStock=[];
% Print cutting patterns
for s = 1:max_stock_bars
    if y_values(s) >= 0.5
        used_len = 0;
        for i = 1:num_rebar_lengths
            var_idx = (s-1) * num_rebar_lengths + i;
            qty = xopt(var_idx);
            if qty > 0
                used_len = used_len + qty * lengths(i);
            end
        end
        bar_waste = stock_length - used_len;
        usedLengthStock = [usedLengthStock ; used_len];
        wasteLengthStock = [wasteLengthStock ; bar_waste];
    end
end
end