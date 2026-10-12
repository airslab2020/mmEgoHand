clc;clear;close all;

samples = 256; % num of samples per chirp
Tx = 3;
loop = 192/Tx;

process_mode = 1; % 0:bin to mat, 1: mat to doppler and angle
if process_mode == 0
%     %% 获取所有文件夹下bin文件,并解析为mat文件
%     base_folder = "D:\zhumengdie\Dataset_RawData\mmWave\23\";
%     save_folder = "D:\zhumengdie\Dataset_ProcessedData\mmWave\23\";
%     files = dir(fullfile(base_folder));
%     folder_nums = size(files,1);
%     folder_names = {};
%     for i = 3:folder_nums
%         folder_names{i-2} = files(i,1).name;
%     end
%     
%     for i = 1:folder_nums-2
%         read_path = strcat(base_folder,folder_names{i},"\adc_data_Raw_0.bin");
%         data = readDCA1000_6843(read_path, samples);
%         save_path_name = strcat(save_folder,folder_names{i});
%         mkdir(save_path_name);
%         save(strcat(save_path_name,"\rawdata.mat"),"data");
%     end
    
    % 获取所有文件夹下bin文件,并解析为mat文件
    base_folder = "D:\zhumengdie\Dataset_RawData\mmWave\";
    save_folder = "D:\zhumengdie\Dataset_ProcessedData\mmWave\";
    files = dir(fullfile(base_folder));
    folder_nums = size(files,1);
    folder_names = {};
    for i = 3:folder_nums
        folder_names{i-2} = files(i,1).name;
    end
    
    for i = 1:folder_nums-2
        subfiles = dir(strcat(base_folder,folder_names{i}));
        subfolder_nums = size(subfiles,1);
        subfolder_names = {};
        for si = 3:subfolder_nums
            subfolder_names{si-2} = subfiles(si,1).name;
        end

        for si = 1:subfolder_nums-2
            read_path = strcat(base_folder,folder_names{i},'\', subfolder_names{si},"\adc_data_Raw_0.bin");
            data = readDCA1000_6843(read_path, samples);
            save_path_name = strcat(save_folder,folder_names{i},'\', subfolder_names{si});
            mkdir(save_path_name);
            save(strcat(save_path_name,"\rawdata.mat"),"data");
        end
    end
elseif process_mode == 1  
%     %% 循环预处理成RangeDoppler和RangeAngle
%     base_folder = "D:\zhumengdie\Dataset_ProcessedData\mmWave_Seg\13\";
%     save_folder = "D:\zhumengdie\Dataset_ProcessedData\mmWave_FFT\";
%     doppler_save_path = save_folder + "RangeDoppler\13\";
%     angle_save_path = save_folder + "RangeAngle\13\";
%     mkdir(doppler_save_path);
%     mkdir(angle_save_path);
%     % 数据参数
%     % tens_action = ['12','#','01','#','13','#','05','#','27','#','28','#','33','#','08','#','24','#','40','#','11'];
%     % special = ['04','#','33','#','08','#','06','#','09','#','37','#','36','#','10','#','07'];
%     frame_period = 50*0.001;                    % 单个frame的周期
%     framenum_onesec = 1 / frame_period;         % 1s中frame的数量
%     framenum_onepiece = framenum_onesec * 5;    % 5s动作单条数据对应的frame数量
%     
%     files = dir(fullfile(base_folder));
%     folder_nums = size(files,1);
%     folder_names = {};
%     for i = 3:folder_nums
%         folder_names{i-2} = files(i,1).name;
%     end
%     
%     for i = 1:folder_nums-2
%         pieces = dir(fullfile(strcat(base_folder,folder_names{i},"\*.mat")));   % 获取所有的mat动作条
%         pieces_num = size(pieces,1);
%         for pn = 1:pieces_num
%             piece_name = pieces(pn,1).name;
%             % 判断是5s动作还是10s动作
%             splitname = strsplit(piece_name,"_");
%             act_name = splitname(2);
%             framenum_onepiece = framenum_onesec * 5;    % 5s动作单条数据对应的frame数量;
%     %         if(contains(tens_action,act_name))
%     %             framenum_onepiece = framenum_onesec * 10;    % 5s动作单条数据对应的frame数量
%     %         else
%     %             framenum_onepiece = framenum_onesec * 5;    % 5s动作单条数据对应的frame数量;
%     %         end
%             
%             % if(contains(special,act_name))
%             generate_3dfft(strcat(base_folder,folder_names{i},"\",piece_name), ...
%                 doppler_save_path,angle_save_path,piece_name,framenum_onepiece);
%             % end
%         end
%     end

    %% 循环预处理成RangeDoppler和RangeAngle
    root_path = 'D:\zhumengdie\Dataset_ProcessedData\mmWave_Seg1\';
    save_folder = 'D:\zhumengdie\Dataset_ProcessedData\mmWave_FFT\';
    rootFolderList = dir(root_path);  
    doppler_save_path = save_folder + "RangeDoppler\";
    angle_save_path = save_folder + "RangeAngle\";
    mkdir(doppler_save_path);
    mkdir(angle_save_path);

     % 获取所有志愿者编号文件夹名称
    volfolder_nums = size(rootFolderList,1);    % 志愿者文件夹数量
    volfolder_namelist = {};                    % 志愿者文件夹名字列表
    for i = 3:volfolder_nums
        volfolder_namelist{i-2} = rootFolderList(i,1).name;
    end
    
    for vol_idx = 1:(volfolder_nums-2)
        % 获取单个志愿者编号文件夹下所有动作类文件夹名称
        base_folder = dir([root_path,volfolder_namelist{vol_idx}]);   % 单个志愿者的动作文件夹根目录
        actfolder_nums = size(base_folder,1);                         % 动作文件夹数量
        actfolder_namelist = {};                                      % 动作文件夹名字列表
        for j = 3:actfolder_nums
            actfolder_namelist{j-2} = base_folder(j,1).name;
        end
    
        frame_period = 50*0.001;                    % 单个frame的周期
        framenum_onesec = 1 / frame_period;         % 1s中frame的数量
        framenum_onepiece = framenum_onesec * 5;    % 5s动作单条数据对应的frame数量

        % 对每一个志愿者文件夹
        for actlist_idx = 1:(actfolder_nums-2)
            % 获取当前文件夹对应的动作编号
            actfolder_fullname = actfolder_namelist{actlist_idx};
            curr_base_path = strcat(root_path,volfolder_namelist{vol_idx},'\',actfolder_namelist{actlist_idx},'\');
            
            pieces = dir(fullfile(strcat(curr_base_path,"\*.mat")));   % 获取所有的mat动作条
            pieces_num = size(pieces,1);
            for pn = 1:pieces_num
                piece_name = pieces(pn,1).name;
                splitname = strsplit(piece_name,"_");
                act_name = splitname(2);
                framenum_onepiece = framenum_onesec * 5;    % 5s动作单条数据对应的frame数量;
                generate_3dfft(strcat(curr_base_path,piece_name), doppler_save_path,angle_save_path,piece_name,framenum_onepiece);
            end
        end
    end
   
end


