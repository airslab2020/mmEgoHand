clc;clear;close all;
base_folder = "C:\Users\HP\Desktop\data\";
files = dir(fullfile(base_folder));
folder_nums = size(files,1);
folder_names = {};
for i = 3:folder_nums
    folder_names{i-2} = files(i,1).name;
end

angle_seq_dir = strcat(base_folder, "\RangeAngle\jumpOrigin.mat");
angle_data_frames = importdata(angle_seq_dir);
doppler_seq_dir = strcat(base_folder,"\RangeDoppler\jumpOrigin.mat");
doppler_data_frames = importdata(doppler_seq_dir);

params = get_params_value();
agl_grid = params.agl_grid;
rng_grid = params.rng_grid;
vel_grid = params.vel_grid;
Frame_Rate = 20;
frame_num = 66;
M(frame_num)=struct('cdata',[],'colormap',[]);
fig = figure('visible','on');
size(angle_data_frames)
for i = 1:frame_num
    surf(agl_grid,rng_grid,squeeze(angle_data_frames(i,:, :)));
    view(0,90)
    % axis([-90 90 0 25]);
    axis([-90 90 0.5 15]);
    grid off
    %axis off
    shading interp
    xlabel('Angle of arrive(degrees)')
    ylabel('Range(meters)')
    % colorbar
    caxis([0,0.2])
    title('Range-Angle heatmap')
    M(i)=getframe(fig);
end
%% 保存doppler热图为视频格式
avi=VideoWriter(strcat(base_folder,"\RangeAngle.avi"),'Motion JPEG AVI');
disp(avi.Path);
avi.FrameRate=Frame_Rate;
avi.Quality=100;
open(avi);
writeVideo(avi,M);
close(avi);

M(frame_num)=struct('cdata',[],'colormap',[]);
fig = figure('visible','on');
for i = 1:frame_num
    surf(vel_grid,rng_grid,squeeze(doppler_data_frames(i,:,:)));
    view(0,90);
    axis([-8 8 0.5 15]);
    grid off
    shading interp
    colorbar
    caxis([0,3e04])
    xlabel('Doppler Velocity (m/s)')
    ylabel('Range(meters)')
    title('Range-Doppler heatmap')
    M(i)=getframe(fig);
end

%% 保存doppler热图为视频格式
avi=VideoWriter(strcat(base_folder,"\RangeDoppler.avi"),'Motion JPEG AVI');
disp(avi.Path);
avi.FrameRate=Frame_Rate;
avi.Quality=100;
open(avi);
writeVideo(avi,M);
close(avi);