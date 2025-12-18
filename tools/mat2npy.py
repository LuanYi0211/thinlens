import os
import scipy.io
import numpy as np
import h5py
# 定义.mat文件所在的文件夹路径和保存.np文件的目标路径
mat_folder_path = "/data1/DOE_Traindata/CAVE_mat/test_512patch/"  # 你的.mat文件夹路径
np_folder_path = '/data1/ll/CAVE_NP_datasets/test_512'  # 保存.np文件的目标路径

# 确保目标路径存在，不存在则创建
if not os.path.exists(np_folder_path):
    os.makedirs(np_folder_path)

# 遍历.mat文件夹中的所有文件
for file_name in os.listdir(mat_folder_path):
    if file_name.endswith('.mat'):
        # 构建.mat文件的完整路径
        mat_file_path = os.path.join(mat_folder_path, file_name)

        # 读取.mat文件
        # mat_data = h5py.File(mat_file_path)['rad']
        mat_data = scipy.io.loadmat(mat_file_path)['rad']
        mat_data = np.array(mat_data)
        mat_data = np.transpose(mat_data, (2, 0, 1))
        # 构建.np文件的保存路径（用相同的文件名但扩展名为.np）
        np_file_name = file_name.replace('.mat', '.npy')
        np_file_path = os.path.join(np_folder_path, np_file_name)

        # 保存为.np文件
        np.save(np_file_path, mat_data)

        print(f'Saved {np_file_name} to {np_folder_path}')