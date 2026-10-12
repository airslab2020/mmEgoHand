base_folder = "D:\zhumengdie\Dataset_ProcessedData\mmWave_FFT\";
files = dir(fullfile(base_folder + "RangeAngle\"));
folder_nums = size(files,1);
folder_names = {};
for vid = 3:folder_nums
    v_names{vid-2} = files(vid,1).name;
end

for vid = 1:folder_nums-2
    angle_seq_dir = strcat(base_folder,"RangeAngle\",v_names{vid},"\");
    doppler_seq_dir = strcat(base_folder,"RangeDoppler\",v_names{vid},"\");
    datas = dir(fullfile(angle_seq_dir));
    a_nums = size(datas,1);
    a_names = {};
    for aid = 3:a_nums
        a_names{aid-2} = datas(aid,1).name;
    end

    for aid = 1:a_nums-2
        angle_data_frames = importdata(strcat(angle_seq_dir,a_names{aid}));
        doppler_data_frames = importdata(strcat(doppler_seq_dir,a_names{aid}));

        size(angle_data_frames)
        size(doppler_data_frames)

        data = cat(3,doppler_data_frames,angle_data_frames);
        save_path = strcat(base_folder,"mmWaveData\",v_names{vid},"\");
        if ~exist(save_path,"dir")
            mkdir(save_path)
        end  
        save(strcat(save_path,a_names{aid}),"data");
    end 
end