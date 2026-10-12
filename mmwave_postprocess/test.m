clc;clear;close all;

samples = 256; % num of samples per chirp
Tx = 3;
loop = 192/Tx;

%% 获得路径和所有文件夹名称
save_path = 'C:\Users\HP\Desktop\clip\';
base_folder = "C:\Users\HP\Desktop\clip\";
% mkdir(strcat(save_path,"RangeDoppler\"));
% mkdir(strcat(save_path,"RangeAngle\"));
generate_3dfft(strcat(base_folder,"28_25_06.mat"), ...
    strcat(save_path,"RD\"),strcat(save_path,"RA\"), ...
    "25",100);
% 
% data = importdata("D:/zhumengdie/Dataset_ProcessedData/mmWave_Seg/13/01/13_01_01.mat");
% dsize = size(data);