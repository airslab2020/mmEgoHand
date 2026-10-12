function params = get_params_value()
% constant parameters
params.c = physconst('LightSpeed');     % (m/s)
params.fc = 60e9;                       % (Hz)
params.lambda = params.c / params.fc;
params.Rx = 4;
params.Tx = 3;

% configuration parameters
params.Fs = 5*10^6;                     
params.sweepSlope = 60e12% 27.013e12;          % S *
params.samples = 256;
params.chirp_num = 64;                    % *
params.idle_time = 5e-6;
params.Tc = 60e-6 + params.idle_time;    % *
params.B = params.sweepSlope * params.Tc;

params.fft_Rang = 256; 
params.fft_Vel = 64; % *
params.fft_Ang = 64; % *
params.num_crop = 0;
params.max_value = 1e+04; 

% 分辨率
params.d_res= params.c / params.B / 2;                                               % 理论上的距离分辨率 c/2B
params.range_res = params.Fs * params.c / params.samples / params.sweepSlope / 2;   % 实际的距离刻度 Fs*c/(2*S*sample_num)
params.range_max = params.Fs * params.c / params.sweepSlope / 2 / 2;            % 实际ADC信号可以区分信号的距离最大值 Fs*c/(2*S) /2 [雷达有正距离和负距离，只取正距离]
params.velocity_res = params.lambda / params.Tc / params.chirp_num / 2;           % 实际的速度刻度 λ/(2*Tc*chirp_num)
params.velocity_max = params.lambda / params.Tc / 4;                       % 实际ADC信号可以区分信号的速度最大值 λ/(4*Tc)

max_range=6;
min_range=0.5;
params.max_r_i = floor(max_range * 2 * params.sweepSlope * params.samples / params.Fs / params.c);
params.min_r_i = floor(min_range * 2 * params.sweepSlope * params.samples / params.Fs / params.c);


% range_grid
freq_res = params.Fs / params.fft_Rang; 
freq_grid = (0:params.fft_Rang-1).'*freq_res;
params.rng_grid = freq_grid*params.c/params.sweepSlope/2; % d = frediff_grid * c / sweepSlope / 2;
% angle_grid
w = linspace(-1,1,params.fft_Ang); 
params.agl_grid = asin(w)*180/pi; % [-1,1]->[-pi/2,pi/2]
% velocity_grid
dop_grid = fftshiftfreqgrid(params.fft_Vel,1/params.Tc); % now fs is equal to 1/Tc
params.vel_grid = dop_grid*params.lambda/2;   % unit: m/s, v = lamda/4*[-fs,fs], dopgrid = [-fs/2,fs/2]

end