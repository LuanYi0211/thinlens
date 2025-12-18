import os

# 定义文件夹路径
folder_path = '/data1/ll/CAVE_NP_datasets/test_512/'

# 遍历文件夹中的所有文件
for file_name in os.listdir(folder_path):
    # 检查文件是否以.np.npy结尾
    if file_name.endswith('.np.npy'):
        # 构建旧文件的完整路径
        old_file_path = os.path.join(folder_path, file_name)

        # 构建新的文件名并替换后缀
        new_file_name = file_name.replace('.np.npy', '.npy')
        new_file_path = os.path.join(folder_path, new_file_name)

        # 重命名文件
        os.rename(old_file_path, new_file_path)
        print(f"Renamed: {file_name} to {new_file_name}")