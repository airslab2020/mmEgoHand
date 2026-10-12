
function generate3dfft = generate_3dfft(read_path, doppler_save_path, angle_save_path, save_file_name, set_frame_number)

params = get_params_value();

% 固有参数
c = params.c;                   % Speed of light in air (m/s)
fc = params.fc;                 % Center frequency (Hz)
lambda = params.lambda;
Rx = params.Rx;
Tx = params.Tx;

% 设置的参数
Fs = params.Fs;
sweepSlope = params.sweepSlope;
samples = params.samples;
chirp_num = params.chirp_num;
Tc = params.Tc;  

fft_Rang = params.fft_Rang;
fft_Vel = params.fft_Vel;
fft_Ang = params.fft_Ang;

d_res = params.d_res;            % 理论上的距离分辨率 c/2B
range_res = params.range_res;        % 实际的距离刻度 Fs*c/(2*S*sample_num)
range_max = params.range_max;        % 实际ADC信号可以区分信号的距离最大值 Fs*c/(2*S) /2 [雷达有正距离和负距离，只取正距离]
velocity_res = params.velocity_res;     % 实际的速度刻度 λ/(2*Tc*chirp_num)
velocity_max = params.velocity_max;     % 实际ADC信号可以区分信号的速度最大值 λ/(4*Tc)

num_crop = params.num_crop;
max_value = params.max_value; % normalization the maximum of data WITH 1843

% Creat grid table
rng_grid = params.rng_grid;
agl_grid = params.agl_grid;
vel_grid = params.vel_grid;

% Algorithm parameters
data_each_frame = samples*chirp_num*Tx;
frame_start = 1;
frame_end = set_frame_number;
Is_Windowed = 1;% 1==> Windowing before doing range and angle fft
Is_plot_rangeDop = 0;
is_win = true;

%% 数据读取
data = importdata(read_path);  % load data as variable data_frames
% data = reshape(data_frames, Rx, samples, Tx, chirp_num, set_frame_number);
% data = permute(data, [5, 3, 2, 1, 4]);          % frame,tx,sample_num,rx_num,chirp_num

%% 减去前一帧信号以消除静态杂波
is_rm_forward = false;
if is_rm_forward
    temp_data = data(2:end, : , : ,: , :) - data(1:end-1, :, :, :, :);
    data(2:end, : ,: , :, :) = temp_data;
end

%% rangefft
is_win = false;
if is_win
    r_win = reshape(hanning(samples), 1, 1, [], 1, 1);  % 窗函数设定
    range_data = data .* r_win;
else
    range_data = data;
end
range_data = fft(range_data,[],3);                   % 在sample_num维度做傅里叶变换

%% mmMesh版静态杂波消除
is_clutter_removal = true;
if is_clutter_removal
    mean_temp = mean(range_data, 5);
    for i = 1 : chirp_num
        range_data(:, :, :, :, i) = range_data(:, :, :, :, i) - mean_temp;
%         range_data(:, :, 1:params.min_r_i, :, i) = 0;
%         range_data(:, :, params.max_r_i:params.samples, :, i) = 0;
    end
end

%% Doppler fft
if is_win
    v_win = reshape(hanning(chirp_num), 1, 1, 1, 1, []);    % 对多普勒fft进行加窗
    doppler_data = range_data .* v_win;
else
    doppler_data = range_data;
end
doppler_data = fftshift(fft(doppler_data,[],5),5);    % 在chirp维度做傅里叶变换
mulitDopplerdata = squeeze(mean(abs(doppler_data()), 4));
dopSize = size(mulitDopplerdata);
Dopdata = squeeze(mulitDopplerdata(:,1,:,:));    %100*256*64

% % 间隔采样
% pick_list = 3:6:set_frame_number;
pick_list = 1:set_frame_number;
RangeDoppler = Dopdata(pick_list,:,:);
save(strcat(doppler_save_path,save_file_name),"RangeDoppler");


% % CFAR detector on Range-Velocity to detect targets 
% % Output format: [doppler index, range index(start from index 1),cell power]
% Pfa = 1e-4; % probability of false alarm
% for i = 1:set_frame_number
%     [Resl_indx] = cfar_RV(squeeze(Dopdata(i,:,:)), fft_Rang, num_crop, Pfa);
%     detout = peakGrouping(Resl_indx);
%     % doppler compensation on Rangedata_even using the max-intensity peak
%     % on each range bin
%     for ri = 1:samples
%         find_idx = find(detout(2, :) == ri);
%         if isempty(find_idx)
%             continue
%         else
%             % pick the first larger velocity
%             pick_idx = find_idx(1);
%             % phase compensation for virtual elements
%             pha_comp_term = exp(-1i * pi * (detout(1,pick_idx)-chirp_num/2-1) / chirp_num);
%             range_data(i, 2, ri, :, :) = range_data(i, 2, ri, :, :) * pha_comp_term;
%         end
%     end
% end

%% Angle FFT
Rangedata_merge = cat(4,range_data(:, 1, :, :, :), range_data(:, 2, :, :, :));
size(Rangedata_merge)
if is_win
    a_win = taylorwin(Rx*2);
    size(a_win)
    angle_data = Rangedata_merge.*reshape(a_win,1,1,1,[],1);
else
    angle_data = Rangedata_merge;
end

size(angle_data)
angle_data = fftshift(fft(angle_data, fft_Ang, 4),4);
% TEST = angle_data(1,1,1,1,1);
[angle_data] = Normalize(angle_data, max_value);
testsize = size(angle_data)
%% polar coordinates
for x = 1:size(agl_grid,2)
    yvalue(x,:) = (sin(agl_grid(x)*pi/180 )).*rng_grid;
end
for t=1:size(agl_grid,2)
    xvalue(t,:) = (cos(agl_grid(t)*pi/180)).*rng_grid;
end
testsize2 = size(angle_data)
%% plot 2D(range-angle)
Xpow = abs(angle_data);
Xpow = squeeze(sum(Xpow,5)/size(Xpow,5));
% 
%     % noisefloor = db2pow(-15);
%     Xsnr=Xpow;
%     % Xsnr = pow2db(Xpow/noisefloor);

% 间隔采样
% pick_list = 3:6:set_frame_number;
pick_list = 1:set_frame_number;
RangeAngle = Xpow(pick_list,:,:);
save(strcat(angle_save_path,save_file_name),"RangeAngle");

end


% [Angdata_crop] = Normalize(Angdata_crop, max_value);
    % fig2 = plot_rangeAng(Angdata_crop,rng_grid(num_crop+1:fft_Rang-num_crop),agl_grid);
%     
%     % test
%     Nr = size(Angdata_crop,1);   %%%length of Chirp(num of rangeffts)
%     Ne = size(Angdata_crop,2);   %%%number of angleffts
%     Nd = size(Angdata_crop,3);   %%%length of chirp loop
% 
%     % polar coordinates
%     for x = 1:size(agl_grid,2)
%         yvalue(x,:) = (sin(agl_grid(x)*pi/180 )).*rng_grid;
%     end
%     for t=1:size(agl_grid,2)
%         xvalue(t,:) = (cos(agl_grid(t)*pi/180)).*rng_grid;
%     end
% 
%     %% plot 2D(range-angle)
%     
%     Xpow = abs(Angdata_crop);
%     Xpow = squeeze(sum(Xpow,3)/size(Xpow,3));
% 
%     % noisefloor = db2pow(-15);
%     Xsnr=Xpow;
%     % Xsnr = pow2db(Xpow/noisefloor);
% 
% %     figure('visible','on')
% %     % figure()
% %     set(gcf,'Position',[10,10,530,420])
% %     [axh] = surf(agl_grid,rng_grid,Xsnr);
% %     view(0,90)
% %     % axis([-90 90 0 25]);
% %     axis([-60 60 0.5 15]);
% %     grid off
% %     axis off
% %     shading interp
% %     xlabel('Angle of arrive(degrees)')
% %     ylabel('Range(meters)')
% %     % colorbar
% %     caxis([0,0.2])
% %     % title('Range-Angle heatmap')
% 
%     AngleData(i,:,:) = Xsnr;

% DopplerData = [];
% AngleData = [];
% for i = frame_start:frame_end
%     % read the data of each frame, and then arrange for each chirps
%     data_frame = data_frames(:, (i-1)*data_each_frame+1:i*data_each_frame);
%     data_chirp = [];
%     for cj = 1:Tx*chirp_num
%         temp_data = data_frame(:, (cj-1)*samples+1:cj*samples);
%         data_chirp(:,:,cj) = temp_data;
%     end
%     
%     % separate the odd-index chirps and even-index chirps for TDM-MIMO with 3 TXs
%     chirp_ones = data_chirp(:,:,1:3:end);
%     chirp_twos = data_chirp(:,:,2:3:end);
%     % chirp_threes = data_chirp(:,:,3:3:end);
%     
%     % permutation with the format [samples, Rx, chirp]
%     chirp_ones = permute(chirp_ones, [2,1,3]);
%     chirp_twos = permute(chirp_twos, [2,1,3]);
%     % chirp_threes = permute(chirp_threes, [2,1,3]);
% 
%     % Range FFT for ones chirps
%     [Rangedata_ones] = fft_range(chirp_ones,fft_Rang,Is_Windowed);
% 
%     % Range FFT for twos chirps
%     [Rangedata_twos] = fft_range(chirp_twos,fft_Rang,Is_Windowed);
% 
%     % Range FFT for threes chirps
%     % [Rangedata_threes] = fft_range(chirp_threes,fft_Rang,Is_Windowed);
% 
%     % 去除静态杂波
%     mean_ones = mean(Rangedata_ones, 3);
%     mean_twos = mean(Rangedata_twos, 3);
%     % mean_threes = mean(Rangedata_threes, 3);
%     for m = 1 : chirp_num
%         Rangedata_ones(:, :, m) = Rangedata_ones(:, :, m) - mean_ones;
%         Rangedata_twos(:, :, m) = Rangedata_twos(:, :, m) - mean_twos;
%         % Rangedata_threes(:, :, m) = Rangedata_threes(:, :, m) - mean_threes;
%     end
% 
%     % Doppler FFT
%     Dopplerdata_ones = fft_doppler(Rangedata_ones, fft_Vel, 0);
%     Dopplerdata_twos = fft_doppler(Rangedata_twos, fft_Vel, 0);
%     % Dopplerdata_threes = fft_doppler(Rangedata_threes, fft_Vel, 0);
%     Dopdata_sum = squeeze(mean(abs(Dopplerdata_ones), 2));
%     
%     % Plot range-Doppler image
%     if Is_plot_rangeDop
%         fig1 = plot_rangeDop(Dopdata_sum,rng_grid,vel_grid);
%         % save(['C:\Users\HP\Desktop\result\RangeDoppler\RawData_Frame',num2str(i),'.mat'],"Dopdata_sum")
%         % saveas(fig1,['C:\Users\HP\Desktop\result\RangeDoppler\Frame',num2str(i),'.jpg'])
%     end
%     DopplerData(i,:,:) = Dopdata_sum;
 
%     % CFAR detector on Range-Velocity to detect targets 
%     % Output format: [doppler index, range index(start from index 1), ...
%     % cell power]
%     Pfa = 1e-4; % probability of false alarm
%     [Resl_indx] = cfar_RV(Dopdata_sum, fft_Rang, num_crop, Pfa);
%     detout = peakGrouping(Resl_indx);
%     
%     % doppler compensation on Rangedata_even using the max-intensity peak
%     % on each range bin
%     for ri = num_crop+1:fft_Rang-num_crop
%         find_idx = find(detout(2, :) == ri);
%         if isempty(find_idx)
%             continue
%         else
%             % pick the first larger velocity
%             pick_idx = find_idx(1);
%             % phase compensation for virtual elements
%             pha_comp_term = exp(-1i * pi * (detout(1,pick_idx)-fft_Vel/2-1) / fft_Vel);
%             Rangedata_twos(ri, :, :) = Rangedata_twos(ri, :, :) * pha_comp_term;
%             % Rangedata_threes(ri, :, :) = Rangedata_threes(ri, :, :) * pha_comp_term;
%         end
%     end
%     
%     Rangedata_merge = [Rangedata_ones, Rangedata_twos];
% %     Rangedata_merge2 = [Rangedata_threes(:,1,:),Rangedata_ones(:,3,:);
% %         Rangedata_threes(:,2,:),Rangedata_ones(:,4,:);
% %         Rangedata_threes(:,3,:),Rangedata_twos(:,1,:);
% %         Rangedata_threes(:,4,:),Rangedata_twos(:,2,:)];
% 
%     % Angle FFT
%     Angdata = fft_angle(Rangedata_merge,fft_Ang,Is_Windowed);   % Azimuth
%     Angdata_crop = Angdata(num_crop + 1:fft_Rang - num_crop, :, :);
%     [Angdata_crop] = Normalize(Angdata_crop, max_value);
%     %fig2 = plot_rangeAng(Angdata_crop,rng_grid(num_crop+1:fft_Rang-num_crop),agl_grid);
%     
%     % test
%     Nr = size(Angdata_crop,1);   %%%length of Chirp(num of rangeffts)
%     Ne = size(Angdata_crop,2);   %%%number of angleffts
%     Nd = size(Angdata_crop,3);   %%%length of chirp loop
% 
%     % polar coordinates
%     for x = 1:size(agl_grid,2)
%         yvalue(x,:) = (sin(agl_grid(x)*pi/180 )).*rng_grid;
%     end
%     for t=1:size(agl_grid,2)
%         xvalue(t,:) = (cos(agl_grid(t)*pi/180)).*rng_grid;
%     end
% 
%     %% plot 2D(range-angle)
%     
%     Xpow = abs(Angdata_crop);
%     Xpow = squeeze(sum(Xpow,3)/size(Xpow,3));
% 
%     % noisefloor = db2pow(-15);
%     Xsnr=Xpow;
%     % Xsnr = pow2db(Xpow/noisefloor);
% 
% %     figure('visible','on')
% %     % figure()
% %     set(gcf,'Position',[10,10,530,420])
% %     [axh] = surf(agl_grid,rng_grid,Xsnr);
% %     view(0,90)
% %     % axis([-90 90 0 25]);
% %     axis([-60 60 0.5 15]);
% %     grid off
% %     axis off
% %     shading interp
% %     xlabel('Angle of arrive(degrees)')
% %     ylabel('Range(meters)')
% %     % colorbar
% %     caxis([0,0.2])
% %     % title('Range-Angle heatmap')
% 
%     AngleData(i,:,:) = Xsnr;
% 
%     % Angle estimation for detected point clouds
%     Dopplerdata_merge = permute([Dopplerdata_ones, Dopplerdata_twos], [2, 1, 3]);
%     [Resel_agl, ~, rng_excd_list] = angle_estim_dets(detout, Dopplerdata_merge, fft_Vel, ...
%         fft_Ang, Rx, Tx-1, num_crop);
%     
%     % Transform bin index to range/velocity/angle
%     Resel_agl_deg = agl_grid(1, Resel_agl)';
%     Resel_vel = vel_grid(detout(1,:), 1);
%     Resel_rng = rng_grid(detout(2,:), 1);
%         
%     % save_det data format below
%     % [range bin, velocity bin, angle bin, power, range(m), velocity (m/s), angle(degree)]
%     save_det_data = [detout(2,:)', detout(1,:)', Resel_agl', detout(3,:)', ...
%         Resel_rng, Resel_vel, Resel_agl_deg];
% 
%     % filter out the points with range_bin within the crop region
%     if ~isempty(rng_excd_list)
%         save_det_data(rng_excd_list, :) = [];
%     end
% %     
% %     % Plot range-angle (RA) image
% %     fig2 = plot_rangeAng(Angdata_crop,rng_grid(num_crop+1:fft_Rang-num_crop),agl_grid);
% % %     saveas(fig2,['C:\Users\HP\Desktop\result\RangeAngle\Frame',num2str(i),'.jpg']);
% % % 
% % %     save(['C:\Users\HP\Desktop\result\PointCloud\Frame',num2str(i),'.mat'],"save_det_data");
%     % Point obtained clouds
%     plot_pointclouds(save_det_data);
%     
% %     %break
% end
% save(['C:\Users\HP\Desktop\result\RangeDoppler','.mat'],"DopplerData")
% save(['C:\Users\HP\Desktop\result\RangeAngle','.mat'],"AngleData")