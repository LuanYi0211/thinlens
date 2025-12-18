import torch
import random
from torch.utils.data import Dataset, DataLoader
import scipy.io as sio
import os
import h5py
import torchvision.transforms.functional as TF
import numpy as np
import scipy
import torch.nn.functional as F
from constants_parameter import lu_illumination_400_700_9_10
# 定义函数来加载 .mat 文件
def load_mat_file(file_path):
    # data = np.array(h5py.File(file_path)['rad'])
    # data = torch.tensor(data)
    data = np.load(file_path)
    data = torch.from_numpy(data)
    return data


class PatchDataset(Dataset):
    def __init__(self, hs_patch_path, transform=None, wave_num=31, patch_size=512,scale_min=0.75, scale_max=1.25, training=True):
        self.hsd_patch_path = hs_patch_path
        self.transform = transform
        self.patch_size = patch_size
        self.scale_min = scale_min
        self.scale_max = scale_max
        # 获取所有小块文件的文件名列表
        self.hs_patches = [os.path.join(hs_patch_path, f) for f in os.listdir(hs_patch_path) if f.endswith('.npy')]

        # 对文件列表进行排序以确保匹配
        self.hs_patches.sort()
        self.wave_num = wave_num
        self.training = training
    def __len__(self):
        return len(self.hs_patches)

    def scale_data(self, data):
        """
        随机缩放数据，缩放比例在 scale_min 和 scale_max 之间
        """
        # 随机选择一个缩放比例
        scale_factor = random.uniform(self.scale_min, self.scale_max)

        # 获取数据尺寸并根据缩放比例计算新尺寸
        h, w = data.shape[-2], data.shape[-1]
        new_h, new_w = int(h * scale_factor), int(w * scale_factor)

        # 使用双线性插值对数据进行缩放
        data_scaled = TF.resize(data, [new_h, new_w], interpolation=TF.InterpolationMode.BILINEAR)

        return data_scaled
    def data_augmentation(self, hs, patch_size):
        # 随机旋转角度：0°, 90°, 180°, 270°
        angles = [0, 90, 180, 270]
        angle = random.choice(angles)

        # 旋转
        if angle != 0:
            hs = torch.rot90(hs, k=angle // 90, dims=[1, 2])

        # 随机水平翻转
        if random.random() > 0.5:
            hs = torch.flip(hs, dims=[2])

        # 随机垂直翻转
        if random.random() > 0.5:
            hs = torch.flip(hs, dims=[1])
        if self.training:
            hs = self.scale_data(hs)
            hs = self.random_crop(hs, patch_size)
        else:
            if hs.shape[-1] != patch_size:
                # 使用 F.interpolate 进行降采样
                hs = F.interpolate(hs.unsqueeze(0), size=(patch_size, patch_size), mode='bilinear', align_corners=False)
                # 去掉多余的维度
                hs = hs.squeeze(0)
        return hs

    def random_crop(self, data, crop_size):
        h, w = data.shape[-2], data.shape[-1]
        top = random.randint(0, h - crop_size)
        left = random.randint(0, w - crop_size)
        cropped_data = data[..., top:top + crop_size, left:left + crop_size]
        return cropped_data

    def overall_min_max_normalize(self, image):
        image_min = image.min()  # 整体最小值
        image_max = image.max()  # 整体最大值
        # normalized_image = (image - image_min) / (image_max - image_min)
        normalized_image = image / image_max
        return normalized_image

    def illumination(self, image):
        illumination = torch.tensor(lu_illumination_400_700_9_10).reshape([-1,1,1])
        illu_image = image * illumination
        return illu_image
    def __getitem__(self, idx):
        hsd_tensor = load_mat_file(self.hs_patches[idx]).to(torch.float32)
        # 量化

        hs = self.data_augmentation(hsd_tensor[:self.wave_num], patch_size=self.patch_size)
        hs = self.illumination(hs)
        hs = hs/65535.0
        hs = self.overall_min_max_normalize(hs)
        return hs
