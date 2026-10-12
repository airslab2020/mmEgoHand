% Put te unziped binary file under the folder as './template data/bin_data/adc_data_0.bin'
clc;
clear;
close all;

samples = 256; % num of samples per chirp
Tx = 3;
loop = 192/Tx;
file_path = "C:\Users\HP\Desktop\data\jumporigin.bin";
data = readDCA1000_6843(file_path, samples);
data_length = length(data);
data_each_frame = samples*loop*Tx;
Frame_num = data_length/data_each_frame;

save("C:\Users\HP\Desktop\data\jumporigin.mat",'data');