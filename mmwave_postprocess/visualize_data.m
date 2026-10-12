clc;clear;close all;
base_folder = "C:\Users\HP\Desktop\head-mmwave\vis_mmwave\mmwave\";
files = dir(fullfile(base_folder));
folder_nums = size(files,1);
folder_names = {};
for i = 3:folder_nums
    folder_names{i-2} = files(i,1).name;
end
s = "08";
angle_seq_dir = strcat(base_folder, "\RA\01_01_",s,"_01.mat");
angle_data_frames = importdata(angle_seq_dir);
doppler_seq_dir = strcat(base_folder,"\RD\01_01_",s,"_01.mat");
doppler_data_frames = importdata(doppler_seq_dir);

params = get_params_value();
agl_grid = params.agl_grid;
rng_grid = params.rng_grid;
vel_grid = params.vel_grid;
Frame_Rate = 20;
frame_num = 40;
M(frame_num)=struct('cdata',[],'colormap',[]);
fig = figure('visible','on',ToolBar='none');
set(gca,'LooseInset',get(gca,'TightInset'));
size(angle_data_frames)
for i = 1:frame_num
    surf(agl_grid,rng_grid,squeeze(angle_data_frames(i,:, :)));
    view(0,90)
    % axis([-90 90 0 25]);
    axis([-90 90 0 6]);
    grid off
    box off
    axis off
    shading interp
    % xlabel('Angle of arrive(degrees)')
    % ylabel('Range(meters)')
    % colorbar
    % caxis([0,0.2])
    % title('Range-Angle heatmap')
    M(i)= getframe(gca);
%     imshow(getfield(M(i), 'cdata'))
    imwrite(getfield(M(i), 'cdata'),strcat(base_folder,"RA\01_01_",s,"_",num2str(i),".jpg"));
end



% %% 保存doppler热图为视频格式
% avi=VideoWriter(strcat(base_folder,"RA\01_01_02_01"),'MPEG-4');
% disp(avi.Path);
% avi.FrameRate=Frame_Rate;
% avi.Quality=100;
% open(avi);
% writeVideo(avi,M);
% close(avi);

M(frame_num)=struct('cdata',[],'colormap',[]);
fig = figure('visible','on');
set(gca,'LooseInset',[0 0 0 0]);
for i = 1:frame_num
    surf(vel_grid,rng_grid,squeeze(doppler_data_frames(i,:,:)));
    view(0,90);
    axis([-8 8 0 6]);
    grid off
    axis off
    box off
    shading interp
    % colorbar
    % caxis([0,3e04])
    % xlabel('Doppler Velocity (m/s)')
    % ylabel('Range(meters)')
    % title('Range-Doppler heatmap')
    M(i)=getframe(gca);
    imwrite(getfield(M(i), 'cdata'),strcat(base_folder,"RD\01_01_",s,"_",num2str(i),".jpg"));
end

% %% 保存doppler热图为视频格式
% avi=VideoWriter(strcat(base_folder,"RD\01_01_02_01"),'MPEG-4');
% disp(avi.Path);
% avi.FrameRate=Frame_Rate;
% avi.Quality=100;
% open(avi);
% writeVideo(avi,M);
% close(avi);