% =========================================================================
% STEP 1: Isolate the 1-Cycle Window for All Three Phases and Apply FFT
% 1A. Define the System Parameters
f_system = 60;                     % Fundamental grid frequency (Hz)
samples_per_cycle = 64;            % As defined in the research methodology
fs = f_system * samples_per_cycle; % Sampling frequency (3840 Hz)
% 1B. Locate the Fault Data
% Your fault block is now configured to trigger at 0.5 seconds.
fault_inception_time = 0.5;   
fault_start_index = round(fault_inception_time * fs) + 1; 
fault_end_index = fault_start_index + samples_per_cycle - 1; 
% 1C. Isolate the 3-Phase Window
% Assuming 'simout1' is your 3-phase current (Iabc).
% We extract all 3 columns simultaneously to create a 64x3 matrix.
% (To process voltage instead, simply change simout1 to simout here)
windowed_signal_3ph = simout1(fault_start_index : fault_end_index, 1:3);
N = size(windowed_signal_3ph, 1);  % This will equal 64 samples
% 1D. Apply the Fast Fourier Transform (FFT) to All Phases
% We preallocate empty 64x3 matrices to hold the frequency data
signal_fft_3ph = zeros(N, 3);
fft_magnitude_3ph = zeros(N, 3);
% Loop through Phase A (column 1), Phase B (column 2), and Phase C (column 3)
for phase = 1:3
    % Compute the FFT for each individual phase
    signal_fft_3ph(:, phase) = fft(windowed_signal_3ph(:, phase));
    
    % Calculate the normalized magnitude for boundary detection
    fft_magnitude_3ph(:, phase) = abs(signal_fft_3ph(:, phase)) / N;
end
% 1E. Create the Frequency Axis (in Radians)
w = (0:N-1) * (2*pi/N);

% =========================================================================
% STEP 2: Define Common Frequency Boundaries (\omega_n) for All Phases
Number_of_Modes = 5; % The N frequency bands (configurable)
% 2A. Create a Composite Spectrum
% Average the FFT magnitudes across the 3 phases to ensure a uniform filter bank
half_N = floor(N/2);
half_w = w(1:half_N);
composite_fft_mag = mean(fft_magnitude_3ph(1:half_N, :), 2);
% Find local maxima (peaks) in this composite spectrum
[peaks, locs] = findpeaks(composite_fft_mag);

% Ensures the algorithm doesn't crash during normal, pre-fault grid operation
if length(peaks) < Number_of_Modes
    Number_of_Modes = length(peaks);
end
if Number_of_Modes < 2
    Number_of_Modes = 2;
    omega_boundaries = pi/4;% Create a default boundary away from the fundamental frequency
else
    [~, sort_idx] = sort(peaks, 'descend');% Sort peaks descending to isolate the most powerful frequencies 
    dominant_locs = locs(sort_idx(1:Number_of_Modes));
    dominant_locs = sort(dominant_locs, 'ascend'); % Sort the locations of these dominant peaks left-to-right
    % 2B. Calculate the common boundaries (\omega_n)
    omega_boundaries = zeros(1, Number_of_Modes - 1);
    for i = 1:(Number_of_Modes - 1)
        midpoint_index = round((dominant_locs(i) + dominant_locs(i+1)) / 2);
        omega_boundaries(i) = half_w(midpoint_index); 
    end
end
% 2C. Calculate the transition ratio (\gamma)
omega_all = [0, omega_boundaries, pi];
ratio = zeros(1, length(omega_all)-2);
for i = 1:(length(omega_all)-2)
    ratio(i) = (omega_all(i+1) - omega_all(i)) / (omega_all(i+1) + omega_all(i));
end
gamma = 0.99 * min(ratio(ratio > 0)); 
% Fallback if gamma fails due to abnormal boundaries
if isempty(gamma) || gamma == 0
    gamma = 0.1; 
end
% 2D. Define the \beta(x) polynomial function
beta_func = @(x) (x.^4) .* (35 - 84*x + 70*(x.^2) - 20*(x.^3));

% =========================================================================
% STEP 3: Construct the Common EWT Filter Bank (\Phi_1 and \Psi_n)
% Guarantees fair feature comparison across all three phases.
mfb = cell(Number_of_Modes, 1);
w_abs = w;
w_abs(w_abs > pi) = 2*pi - w_abs(w_abs > pi);
% 3A. Build the Scaling Function \Phi_1
phi = zeros(N, 1);
w1 = omega_boundaries(1);
for k = 1:N
    omega = w_abs(k);
    if omega <= (1 - gamma) * w1
        phi(k) = 1;
    elseif omega >= (1 - gamma) * w1 && omega <= (1 + gamma) * w1
        x = (1 / (2 * gamma * w1)) * (omega - (1 - gamma) * w1);
        phi(k) = cos((pi / 2) * beta_func(x));
    end
end
mfb{1} = phi;
% 3B. Build the Empirical Wavelet Functions \Psi_n
for n = 1:(Number_of_Modes - 1)
    psi = zeros(N, 1);
    wn = omega_boundaries(n);
    if n < (Number_of_Modes - 1)
        wn_next = omega_boundaries(n+1);
    else
        wn_next = pi; 
    end
    
    for k = 1:N
        omega = w_abs(k);
        if omega >= (1 + gamma) * wn && omega <= (1 - gamma) * wn_next
            psi(k) = 1;
        elseif omega >= (1 - gamma) * wn_next && omega <= (1 + gamma) * wn_next
            if wn_next ~= pi 
                x = (1 / (2 * gamma * wn_next)) * (omega - (1 - gamma) * wn_next);
                psi(k) = cos((pi / 2) * beta_func(x));
            else
                psi(k) = 1; 
            end
        elseif omega >= (1 - gamma) * wn && omega <= (1 + gamma) * wn
            x = (1 / (2 * gamma * wn)) * (omega - (1 - gamma) * wn);
            psi(k) = sin((pi / 2) * beta_func(x));
        end
    end
    mfb{n+1} = psi; 
end

% =========================================================================
% STEP 4: Apply Filters and IFFT for All Three Phases
ewt_3ph = cell(Number_of_Modes, 1);
for k = 1:Number_of_Modes
    % Multiply the 64x3 FFT matrix by the 64x1 filter vector. 
    % MATLAB automatically applies the filter to all 3 columns simultaneously.
    filtered_signal_fft = signal_fft_3ph .* mfb{k};
    % IFFT works column-by-column, converting all 3 phases back to time domain
    ewt_3ph{k} = real(ifft(filtered_signal_fft)); 
end


% =========================================================================
% STEP 5: Extract All 5 Features for Each Phase
c_matrix = ewt_3ph{2};% Target the 2nd-level decomposition matrix (64x3) for EWT features 
% Preallocate arrays to hold the features for Phase A(1), B(2), and C(3)
Energy_Feature = zeros(1, 3);
Entropy_Feature = zeros(1, 3);
MAD_Feature = zeros(1, 3);
SVD_Feature = zeros(1, 3);
StdDev_Feature = zeros(1, 3);
for phase = 1:3
    c = c_matrix(:, phase);% EWT-Based Features (From Mode 2)
    Energy_Feature(phase) = sum(abs(c).^2);    % 1. Energy
    p = abs(c) / sum(abs(c));    % 2. Shannon Entropy
    p = p(p > 0); 
    Entropy_Feature(phase) = -sum(p .* log(p));
    MAD_Feature(phase) = median(abs(c - median(c))); % 3. MAD
    raw_sig = windowed_signal_3ph(:, phase); %Raw Signal Features     
    SVD_Feature(phase) = svd(raw_sig);    % 4. Singular Value Decomposition (SVD)
    % svd() on a 1D column vector returns its single singular value 
    StdDev_Feature(phase) = std(raw_sig);    % 5. Standard Deviation
end

% =========================================================================
% STEP 6: Continuous 3-Phase Feature Tracking & Visualization
total_len = length(simout1(:, 1));
window_len = 64; 
% Preallocate tracking matrices (Rows = time steps, Columns = 3 Phases)
E_track = zeros(total_len, 3);
S_track = zeros(total_len, 3);
MAD_track = zeros(total_len, 3);
SVD_track = zeros(total_len, 3);
StdDev_track = zeros(total_len, 3);
% Slide the window step-by-step through the 1.5s signal
for i = 1 : (total_len - window_len)
    % Extract the 64x3 matrix for this specific sliding window
    win_sig = simout1(i : i + window_len - 1, 1:3);
    for phase = 1:3
        raw_sig = win_sig(:, phase);
        win_fft = fft(raw_sig); % Move to frequency domain
        c_mode2 = real(ifft(win_fft .* mfb{2})); % Apply the Mode 2 filter we built in Step 3
        % Calculate all 5 features for this specific timestamp & phase
        E_track(i + window_len, phase) = sum(abs(c_mode2).^2);
        p = abs(c_mode2) / sum(abs(c_mode2));
        p = p(p > 0);
        if isempty(p)
            S_track(i + window_len, phase) = 0;
        else
            S_track(i + window_len, phase) = -sum(p .* log(p));
        end
        MAD_track(i + window_len, phase) = median(abs(c_mode2 - median(c_mode2)));
        SVD_track(i + window_len, phase) = svd(raw_sig);
        StdDev_track(i + window_len, phase) = std(raw_sig);
    end
end

% -------------------------------------------------------------------------
% STEP 7: Plotting the Results
t_full = (0:total_len-1) * (1/fs);
% Create a tall figure to accommodate the 6 overlaid subplots
figure('Name', '3-Phase Fault Feature Tracking', 'Position', [100, 50, 700, 950]);
% Custom colors: Phase A (Black), Phase B (Blue), Phase C (Red)
colors = {'k', 'b', 'r'}; 
% 1. Plot the Full 3-Phase Grid Signal
subplot(6,1,1);
hold on;
for p = 1:3, plot(t_full, simout1(:, p), colors{p}, 'LineWidth', 1); end
title('Full 1.5-Second 3-Phase Signal');
ylabel('Current (A)');
legend('Phase A', 'Phase B', 'Phase C', 'Location', 'best');
grid on; hold off;
% 2. Plot Energy (E)
subplot(6,1,2);
hold on;
for p = 1:3, plot(t_full, E_track(:, p), colors{p}, 'LineWidth', 1.2); end
title('Energy (E) over time');
xline(0.5, 'r--'); xline(0.7, 'r--');
ylabel('E'); grid on; hold off;
% 3. Plot Shannon Entropy (S)
subplot(6,1,3);
hold on;
for p = 1:3, plot(t_full, S_track(:, p), colors{p}, 'LineWidth', 1.2); end
title('Shannon Entropy (S) over time');
xline(0.5, 'r--'); xline(0.7, 'r--');
ylabel('S'); grid on; hold off;
% 4. Plot MAD (\eta)
subplot(6,1,4);
hold on;
for p = 1:3, plot(t_full, MAD_track(:, p), colors{p}, 'LineWidth', 1.2); end
title('Median Absolute Deviation (\eta) over time');
xline(0.5, 'r--'); xline(0.7, 'r--');
ylabel('\eta'); grid on; hold off;
% 5. Plot SVD (\lambda)
subplot(6,1,5);
hold on;
for p = 1:3, plot(t_full, SVD_track(:, p), colors{p}, 'LineWidth', 1.2); end
title('Singular Value Decomposition (\lambda) over time');
xline(0.5, 'r--'); xline(0.7, 'r--');
ylabel('\lambda'); grid on; hold off;
% 6. Plot Standard Deviation (\sigma)
subplot(6,1,6);
hold on;
for p = 1:3, plot(t_full, StdDev_track(:, p), colors{p}, 'LineWidth', 1.2); end
title('Standard Deviation (\sigma) over time');
xline(0.5, 'r--'); xline(0.7, 'r--');
xlabel('Time (s)'); ylabel('\sigma'); grid on; hold off;

% =========================================================================
% STEP 8: Visualize 3-Phase EWT Modes (IMF Style) During Fault
% 8A. Build a Full-Length Filter Bank for the entire 1.5s simulation
N_full = size(simout1, 1);
w_full = (0:N_full-1) * (2*pi/N_full);
w_abs_full = w_full;
w_abs_full(w_abs_full > pi) = 2*pi - w_abs_full(w_abs_full > pi);
mfb_full = cell(Number_of_Modes, 1);
% Rebuild Mode 1 (Low-Pass) for N_full
phi_full = zeros(N_full, 1);
w1 = omega_boundaries(1);
for k = 1:N_full
    omega = w_abs_full(k);
    if omega <= (1 - gamma) * w1
        phi_full(k) = 1;
    elseif omega >= (1 - gamma) * w1 && omega <= (1 + gamma) * w1
        x = (1 / (2 * gamma * w1)) * (omega - (1 - gamma) * w1);
        phi_full(k) = cos((pi / 2) * beta_func(x));
    end
end
mfb_full{1} = repmat(phi_full, 1, 3); % Duplicate for 3 columns (Phase A, B, C)
% Rebuild Mode 2 (First Band-Pass / IMF1) for N_full
psi_full = zeros(N_full, 1);
wn = omega_boundaries(1);
if 1 < (Number_of_Modes - 1)
    wn_next = omega_boundaries(2);
else
    wn_next = pi; 
end
for k = 1:N_full
    omega = w_abs_full(k);
    if omega >= (1 + gamma) * wn && omega <= (1 - gamma) * wn_next
        psi_full(k) = 1;
    elseif omega >= (1 - gamma) * wn_next && omega <= (1 + gamma) * wn_next
        if wn_next ~= pi 
            x = (1 / (2 * gamma * wn_next)) * (omega - (1 - gamma) * wn_next);
            psi_full(k) = cos((pi / 2) * beta_func(x));
        else
            psi_full(k) = 1; 
        end
    elseif omega >= (1 - gamma) * wn && omega <= (1 + gamma) * wn
        x = (1 / (2 * gamma * wn)) * (omega - (1 - gamma) * wn);
        psi_full(k) = sin((pi / 2) * beta_func(x));
    end
end
mfb_full{2} = repmat(psi_full, 1, 3); % Duplicate for 3 columns
% 8B. Apply the Filters to the Full 3-Phase Signal
fft_full_3ph = zeros(N_full, 3);
for phase = 1:3
    fft_full_3ph(:, phase) = fft(simout1(:, phase));
end
% Extract the full-length Mode 1 (IMF2 equivalent) and Mode 2 (IMF1 equivalent)
ewt_mode1_full = real(ifft(fft_full_3ph .* mfb_full{1}));
ewt_mode2_full = real(ifft(fft_full_3ph .* mfb_full{2}));
% 8C. Isolate the specific plotting window (128 samples centered on fault)
fault_sample = round(0.5 * fs) + 1; % Fault triggers at 0.5s
plot_start = fault_sample - 60;     % Start 60 samples before fault
plot_end = plot_start + 127;        % End 67 samples after (128 samples total)
sample_axis = 0:127; % X-axis from 0 to ~120 to match your image exactly
% 8D. Generate the Overlaid IMF Plot
figure('Name', 'EWT Decomposed IMFs (Fault Window)', 'Position', [200, 150, 700, 600]);
colors = {'#0072BD', '#D95319', '#EDB120'}; % Blue (Ph A), Orange/Red (Ph B), Yellow (Ph C)
% Plot IMF1 (High-Frequency Detail / EWT Mode 2)
subplot(2,1,1);
hold on;
for p = 1:3
    plot(sample_axis, ewt_mode2_full(plot_start:plot_end, p), 'Color', colors{p}, 'LineWidth', 1.2);
end
title('EWT');
ylabel('IMF1 (mag.)');
xlabel('Samples');
xlim([0 127]);
legend('Phase A', 'Phase B', 'Phase C', 'Location', 'best');
grid on;
hold off;
% Plot IMF2 (Low-Frequency Approximation / EWT Mode 1)
subplot(2,1,2);
hold on;
for p = 1:3
    plot(sample_axis, ewt_mode1_full(plot_start:plot_end, p), 'Color', colors{p}, 'LineWidth', 1.2);
end
ylabel('IMF2 (mag.)');
xlabel('Samples');
xlim([0 127]);
grid on;
hold off;
% 8E. Combine Features into a Single Matrix ---
feature_matrix = [ ...
    Energy_Feature; ...
    Entropy_Feature; ...
    MAD_Feature; ...
    StdDev_Feature; ...
    SVD_Feature ...
];
%  Define Labels 
row_labels = {'Energy_Feature', 'Entropy_Feature', 'MAD_Feature', 'StdDev_Feature', 'SVD_Feature'};
column_labels = {'Phase_1', 'Phase_2', 'Phase_3'};
% Create and Display the Table
feature_table = array2table(feature_matrix, ...
    'RowNames', row_labels, ...
    'VariableNames', column_labels);
fprintf('\n=======================================\n');
fprintf('        PHASE FEATURE SUMMARY          \n');
fprintf('=======================================\n\n');
disp(feature_table);