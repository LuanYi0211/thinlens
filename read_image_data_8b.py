import numpy as np
import cv2
import os
import argparse
from tqdm import tqdm


def raw_to_png(input_path, output_path, image_size):
    """
    将BayerRG8格式的RAW图像转换为16位PNG

    参数:
        input_path (str): 输入RAW文件路径
        output_path (str): 输出PNG文件路径
    """
    # 检查文件大小是否正确 (2048x2048 8bit = 4,194,304 字节)
    file_size = os.path.getsize(input_path)
    expected_size = image_size * image_size
    if file_size != expected_size:
        raise ValueError(f"文件大小错误: 预期 {expected_size} 字节, 实际 {file_size} 字节")

    # 读取RAW数据
    raw_data = np.fromfile(input_path, dtype=np.uint8)

    # 重塑为2048x2048数组
    bayer_image = raw_data.reshape((image_size, image_size))

    # 转换为16位 (通过复制位到高8位和低8位)
    # 相当于将8位值v扩展为16位的 (v << 8) | v = v * 257
    bayer_image_16bit = np.left_shift(bayer_image.astype(np.uint16), 8) | bayer_image

    # 使用OpenCV进行Bayer去马赛克 (RGGB格式)
    # 注意: OpenCV的COLOR_BayerRG2RGB对应RGGB模式
    rgb_image = cv2.cvtColor(bayer_image_16bit, cv2.COLOR_BayerRG2RGB)

    # 保存为16位PNG
    cv2.imwrite(output_path, rgb_image)
    print(f"转换成功! 已保存至 {output_path}")


def batch_convert_folder(input_folder, output_folder,image_size):
    """
    批量转换文件夹中的所有RAW文件

    参数:
        input_folder (str): 输入文件夹路径
        output_folder (str): 输出文件夹路径
    """
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 获取所有RAW文件 (支持.raw/.bin/.r8扩展名)
    raw_files = []
    for ext in ['.raw', '.bin', '.r8']:
        raw_files.extend([f for f in os.listdir(input_folder)
                          if f.lower().endswith(ext)])

    if not raw_files:
        print(f"在 {input_folder} 中未找到RAW文件")
        return

    print(f"找到 {len(raw_files)} 个RAW文件, 开始转换...")

    # 使用进度条显示转换进度
    success_count = 0
    for filename in tqdm(raw_files, desc="转换进度"):
        input_path = os.path.join(input_folder, filename)
        output_path = os.path.join(output_folder,
                                   os.path.splitext(filename)[0] + ".png")

        if raw_to_png(input_path, output_path, image_size):
            success_count += 1

    print(f"\n转换完成! 成功: {success_count}/{len(raw_files)} 个文件")
    print(f"输出目录: {os.path.abspath(output_folder)}")


if __name__ == "__main__":
    # 设置命令行参数
    input_folder= './raw/'
    output_folder = './real_data/'
    # 执行批量转换
    batch_convert_folder(input_folder, output_folder, 4504)




