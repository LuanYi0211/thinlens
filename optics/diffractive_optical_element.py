import torch
import torch.nn as nn
from abc import ABC
import numpy as np
import scipy.io as sio
import math
from constants_parameter import BASE_PLANE_THICKNESS
from .util import complex_exponent_torch
import torch.nn.functional as F

class DOELayer(ABC, nn.Module):
    @staticmethod
    # 计算由 height_map（高度图）引起的光学相位延迟
    def shift_phase_according_to_height_map(input_field, height_map, wave_lengths, wavelength_to_refractive_index_func):
        """
        Calculates the phase shifts created by a height map with certain refractive index for light with specific wave length.

        Args:
            input_field: Input field.
            height_map: DOE height map.
            wave_lengths: Wavelength list.
            wavelength_to_refractive_index_func:  Refractive index function of the DOE material.

        Returns: Modulated wave field.
        """
        # print(input_field.size())
        # 计算DOE材料的折射率 $n$ 与空气折射率 (近似为1) 的差值 $(n - 1)$
        delta_n = torch.Tensor(wavelength_to_refractive_index_func(wave_lengths) - 1).cuda()
        # 计算每个波长的波数
        wave_numbers = torch.Tensor(2. * np.pi / wave_lengths).cuda()
        wave_numbers = wave_numbers.reshape([1, 1, 1, -1])
        # 计算相位延迟
        phi = wave_numbers * delta_n * height_map
        # 将相位 $\phi$ 转换为复数相位因子 $e^{i\phi}$
        phase_shifts = complex_exponent_torch(phi) # to [bs,1024,1024,31]
        phase_shifts = torch.permute(phase_shifts, [0,3,1,2]) # to [bs,31,1024,1024]
        # input_field = tf.cast(input_field, tf.complex64)
        input_field = input_field.to(dtype=torch.complex64).cuda()
        # print(input_field.size())
        # print(phase_shifts.size())

        # 将DOE的相位因子（透射函数）与入射光场（input_field）相乘，完成对光场的调制。
        shifted_field = torch.mul(input_field, phase_shifts)
        return shifted_field
    
    
    @staticmethod
    # 模拟制造过程中的蚀刻深度误差，在DOE的高度图上添加一个在 [-tolerance, +tolerance] 范围内的均匀随机噪声
    def add_height_map_noise(height_map, tolerance=None):
        if tolerance is not None:
            noise = torch.Tensor(height_map.shape).uniform_(-tolerance, tolerance).cuda()
            height_map = height_map + noise
            # torch.uniform(from,to)
            # torch.Tensor(2, 3).uniform_(-40e-9, +40e-9)
            # Logger.i("Simulated fabrication noise on height map: %0.2e" % tolerance)
        return height_map
    
    def preprocess_height_map(self, training=None, testing=None):
        return NotImplemented

    # 高级封装。首先（可选地）添加制造噪声，然后调用 shift_phase_according_to_height_map 来执行核心的相位调制。
    def modulate(self, input_field, preprocessed_height_map, height_tolerance, wave_length_list,
                 wavelength_to_refractive_index_func):
        
        preprocessed_height_map = self.add_height_map_noise(preprocessed_height_map, tolerance=height_tolerance)
        return self.shift_phase_according_to_height_map(
            input_field=input_field,
            height_map=preprocessed_height_map,
            wave_lengths=wave_length_list,
            wavelength_to_refractive_index_func=wavelength_to_refractive_index_func)


# 计算要达到某个特定相位（例如 $\pi$ 或 $2\pi$）所需的目标蚀刻深度
def phase_to_height_with_material_refractive_idx_func(_phase, _wavelength, _refractive_index_function):
    return _phase / (2 * np.pi / _wavelength) / (_refractive_index_function(_wavelength) - 1)

def init_doe_layer_normal(mean, std, size):
    init_normal = torch.normal(mean = mean, std = std, size = size).cuda()
    return init_normal

def init_doe_layer_ones(size):
    init_normal = torch.ones(size).cuda()
    return init_normal

def init_rings_layer_randn(size):
    # 创建一个长度为 n 的张量，其第 i 个元素为 1/n * i
    tensor = torch.tensor([i / size for i in range(size)], dtype=torch.float32).cuda()

    # 生成随机索引
    indices = torch.randperm(size)

    # 打乱张量
    shuffled_tensor = tensor[indices]
    return shuffled_tensor

def init_doe_layer_randn(size):
    init_normal = torch.randn(size).cuda()
    return init_normal

# 在前向传播中，它执行 torch.round(x)，将连续值（如0.3）量化（四舍五入）为离散值（如0.0）。这模拟了DOE制造时的离散高度（例如16阶）
# 在反向传播中，由于 torch.round 的导数处处为0（或未定义），梯度无法回传。x.detach() 会阻断来自 round 路径的梯度，而 + x 会创建一条“捷径”，使得梯度直接从输出“跳过” round 操作，原封不动地传回给 x。
# 目的：在训练时模拟离散化（量化）的前向传播效果，同时允许梯度在反向传播时平滑地流动。
def tensor_round(x):
    return torch.round(x) - x.detach() + x

def norm_to_0_1(x):
    return (x + 1) * 0.5


# 固定的、不可训练的DOE
class FixedDOELayer(DOELayer):
    def read_fixed_height_map(self, height_map_path):
        height_map_initializer = sio.loadmat(height_map_path)
        height_map_initializer = height_map_initializer['height_map']
        height_map_initializer = height_map_initializer * 1e-6
        height_map_initializer = torch.from_numpy(height_map_initializer)

        return height_map_initializer

    # 使用 sio.loadmat 从一个 .mat 文件中加载一个预先计算好的 height_map。
    def __init__(self, wave_length_list, wavelength_to_refractive_index_func, height_map_initializer=None,
                 height_tolerance=None, name="FixedDOELayer",*args, **kwargs):
        super(FixedDOELayer, self).__init__()
        self.wave_length_list = wave_length_list
        self.wavelength_to_refractive_index_func = wavelength_to_refractive_index_func
        self.height_map_initializer = self.read_fixed_height_map(height_map_path=height_map_initializer)

        self.height_tolerance = height_tolerance
        self.height_map_shape = None
        self.weight_height_map = None

    def preprocess_height_map(self):
        self.weight_height_map = self.height_map_initializer.cuda()
        return self.weight_height_map

    # 在前向传播时，它只是简单地使用这个加载进来的、固定的 height_map 来调制输入光场。
    # 这个层没有可训练的参数。
    def forward(self, inputs):
        return self.modulate(input_field=inputs,
                             preprocessed_height_map=self.preprocess_height_map(),
                             height_tolerance=self.height_tolerance,
                             wave_length_list=self.wave_length_list,
                             wavelength_to_refractive_index_func=self.wavelength_to_refractive_index_func)
# TODO:KAN ZHE GE
class SymmetricDOELayer(DOELayer):
    def read_fixed_height_map(self, height_map_path):
        
        height_map_initializer = sio.loadmat(height_map_path)
        height_map_initializer = height_map_initializer['height_map']
        height_map_initializer = height_map_initializer * 1e-6
        height_map_initializer = torch.from_numpy(height_map_initializer)
        
        return height_map_initializer


    # 为了强制DOE具有径向对称性，它不直接学习2D的高度图，而是学习一个1D的"径向剖面"
    def __init__(self, wave_length_list, wavelength_to_refractive_index_func,
                 height_map_initializer=None,doe_resolution=1024,ps=1e-6,f=50*1e3,up_sample_rate=1,
                 height_tolerance=None, doe_level=16, quantization_height_base_wavelength=700 * 1e-9,
                 height_base_learnable=False, height_base_start=2 * np.pi * 1.5, height_base_end=2 * np.pi * 3.0,
                 quantization_height_base_phase=np.pi * 2.0, name="GeneDOELayer"):
        super(SymmetricDOELayer, self).__init__()
        self.wave_length_list = wave_length_list
        self.wavelength_to_refractive_index_func = wavelength_to_refractive_index_func
        self.quantization_height_base_phase = quantization_height_base_phase
        self.quantization_height_base_wavelength = quantization_height_base_wavelength
        # self.height_map_initializer = self.read_fixed_height_map(height_map_path = height_map_initializer)
        self.doe_level = doe_level
        self.height_tolerance = height_tolerance
        self.height_map_shape = None
        self.radius = doe_resolution//2
        self.diameter = self.radius * 2

        self.weight_height_map = nn.Parameter((init_doe_layer_randn(doe_resolution//2) * 0.001), requires_grad = True).cuda()
        
        self.base_plane_thickness = 2e-3

        self.quantization_base_height = phase_to_height_with_material_refractive_idx_func(
            _phase = self.quantization_height_base_phase,
            _wavelength = self.quantization_height_base_wavelength,
            _refractive_index_function = self.wavelength_to_refractive_index_func)


    # 将1D的 weight_height_map 转换为2D的高度图。
    def preprocess_height_map(self):
        # 将可训练权重从 [-1, 1] 归一化到 [0, 1]
        weight_height_map = self.weight_height_map.clamp(min=-1, max=1)
        weight_height_map = (weight_height_map + 1) * 0.5

        # 使用STE（tensor_round）将 [0, 1] 范围内的连续值量化为 self.doe_level (例如16) 个离散的阶梯
        weight_height_map = tensor_round(weight_height_map * (self.doe_level - 1)) / (self.doe_level - 1)
        # weight_height_map = torch.round(weight_height_map * (self.doe_level - 1)) / (self.doe_level - 1)
        
        # 将量化后的 [0, 1] 值转换为物理蚀刻深度
        weight_height_map = self.base_plane_thickness - (weight_height_map * self.quantization_base_height)

        # 创建2D坐标网格并计算每个像素到中心的距离
        x, y = torch.meshgrid(
            torch.arange(0, self.diameter, dtype=torch.float32, device="cuda"),
            torch.arange(0, self.diameter, dtype=torch.float32, device="cuda"),
            indexing="xy"
        )

        # 中心化坐标（直接基于 Tensor 操作）
        x = x - self.radius + 0.5
        y = y - self.radius + 0.5

        # 计算距离（完全在 GPU 上）
        radius_distance = torch.sqrt(x ** 2 + y ** 2)
   
        height_map_quad = torch.where(torch.logical_and(torch.less(radius_distance, 1.0),
                                                  torch.greater_equal(radius_distance, 0.0)),
                                   weight_height_map[0], 0.0)

        # 这个循环遍历1D的 weight_height_map（参数 r 代表半径），并将 weight_height_map[r] 的高度值“画”在2D图上所有径向距离 radius_distance 位于 [r, r+1) 范围内的像素上
        for r in range(1, self.radius - 1):
            height_map_quad += torch.where(torch.logical_and(torch.less(radius_distance, (r + 1)),
                                                       torch.greater_equal(radius_distance, r)),
                                        weight_height_map[r], 0.0)
        # height_map_quad = weight_height_map[radius_distance.view(-1,).long()].view(self.diameter, self.diameter)
        height_map_quad = height_map_quad.unsqueeze(0).unsqueeze(3)

        return height_map_quad
        
    def forward(self, inputs):

        return self.modulate(input_field = inputs,
                             preprocessed_height_map = self.preprocess_height_map(),
                             height_tolerance = self.height_tolerance,
                             wave_length_list = self.wave_length_list,
                             wavelength_to_refractive_index_func = self.wavelength_to_refractive_index_func)

# TODO : KAN ZHE GE
# 定义一个可训练的DOE，它与一个固定的薄透镜（Thin Lens）相位相结合
# 给DOE一个固定的、理想的薄透镜来提供基本的聚焦力，然后让DOE（weight_height_map）只学习对这个理想透镜的修正（例如，校正色差、球差等）。
class SymmetricDOEThinlensLayer(DOELayer):
    def read_fixed_height_map(self, height_map_path):
        height_map_initializer = sio.loadmat(height_map_path)
        height_map_initializer = height_map_initializer['height_map']
        # height_map_initializer = height_map_initializer * 1e-6
        height_map_initializer = torch.from_numpy(height_map_initializer)

        return height_map_initializer

    def __init__(self, wave_length_list, wavelength_to_refractive_index_func,f=50 * 1e-3,
                 height_map_initializer=None, doe_resolution=1024,ps=1e-6,up_sample_rate=2,
                 height_tolerance=None, doe_level=16, quantization_height_base_wavelength=700 * 1e-9,
                 height_base_learnable=False, height_base_start=2 * np.pi * 1.5, height_base_end=2 * np.pi * 3.0,
                 quantization_height_base_phase=np.pi * 2.0, name="GeneDOELayer"):
        super(SymmetricDOEThinlensLayer, self).__init__()
        self.wave_length_list = wave_length_list
        self.wavelength_to_refractive_index_func = wavelength_to_refractive_index_func
        self.quantization_height_base_phase = quantization_height_base_phase
        self.quantization_height_base_wavelength = quantization_height_base_wavelength
        # self.height_map_initializer = self.read_fixed_height_map(height_map_path = height_map_initializer)
        self.doe_level = doe_level
        self.height_tolerance = height_tolerance
        self.height_map_shape = None
        self.radius = doe_resolution // 2
        self.diameter = self.radius * 2
        self.weight_height_map = nn.Parameter((init_doe_layer_randn(doe_resolution // 2) * 0.001),
                                              requires_grad=True).cuda()
        self.height_map_initializer = height_map_initializer
        # 焦距
        self.f = f
        self.base_plane_thickness = 2e-3
        self.up_sample_rate = up_sample_rate
        self.quantization_base_height = phase_to_height_with_material_refractive_idx_func(
            _phase=self.quantization_height_base_phase,
            _wavelength=self.quantization_height_base_wavelength,
            _refractive_index_function=self.wavelength_to_refractive_index_func)

        self.x, self.y = torch.meshgrid(
            torch.linspace(-self.radius, self.radius, doe_resolution,device='cuda'),
            torch.linspace(-self.radius, self.radius, doe_resolution,device="cuda"),
            indexing="xy",
        )

        self.up_x, self.up_y = torch.meshgrid(
            torch.linspace(-self.radius*ps, self.radius*ps, int(doe_resolution*up_sample_rate),device='cuda'),
            torch.linspace(-self.radius*ps, self.radius*ps, int(doe_resolution*up_sample_rate),device="cuda"),
            indexing="xy",
        )

        self.dist = torch.sqrt(self.x ** 2 + self.y ** 2).long()
        self.dist[self.dist > self.radius] = self.radius

        # 计算理想薄透镜的相位
        phase_map = -2 * torch.pi * (self.up_x ** 2 + self.up_y ** 2) / ((2 * (self.f * torch.from_numpy(self.wave_length_list)).cuda()).view(31,1,1))
        # 保存这个预先计算好的透镜相位图
        self.thinlens_map = torch.remainder(phase_map, 2 * torch.pi).unsqueeze(0)
        if self.height_map_initializer is not None:
            self.initial_heightmap = self.read_fixed_height_map(height_map_initializer)
    def preprocess_height_map(self):
        weight_height_map = torch.zeros(self.radius+1).cuda()
        weight_height_map[-1] = -1
        weight_height_map[:-1] = self.weight_height_map.clamp(min=-1, max=1)
        weight_height_map = (weight_height_map + 1) * 0.5

        weight_height_map = tensor_round(weight_height_map * (self.doe_level - 1)) / (self.doe_level - 1)
        # weight_height_map = torch.round(weight_height_map * (self.doe_level - 1)) / (self.doe_level - 1)

        weight_height_map = self.base_plane_thickness - (weight_height_map * self.quantization_base_height)

        # height_map_quad = torch.where(torch.logical_and(torch.less(radius_distance, 1.0),
        #                                                 torch.greater_equal(radius_distance, 0.0)),
        #                               weight_height_map[0], 0.0)
        #
        # for r in range(1, self.radius - 1):
        #     height_map_quad += torch.where(torch.logical_and(torch.less(radius_distance, (r + 1)),
        #                                                      torch.greater_equal(radius_distance, r)),
        #                                    weight_height_map[r], 0.0)
        height_map_quad = weight_height_map[self.dist.view((-1,))].view(self.diameter, self.diameter)

        if self.up_sample_rate != 1:
            height_map_quad = F.interpolate(
                        height_map_quad.unsqueeze(0).unsqueeze(0),
                        scale_factor=self.up_sample_rate,
                        mode='nearest',
            )
            height_map_quad.squeeze(0).squeeze(0)

        height_map_quad = height_map_quad.unsqueeze(0).unsqueeze(0)
        height_map_quad = height_map_quad.permute(0,2,3,1)

        return height_map_quad

    def modulate(self, input_field, preprocessed_height_map, height_tolerance, wave_length_list,
                 wavelength_to_refractive_index_func):

        preprocessed_height_map = self.add_height_map_noise(preprocessed_height_map, tolerance=height_tolerance)
        return self.shift_phase_according_to_height_map(
            input_field=input_field,
            thinlens_map=self.thinlens_map,
            height_map=preprocessed_height_map,
            wave_lengths=wave_length_list,
            wavelength_to_refractive_index_func=wavelength_to_refractive_index_func)

    @staticmethod
    def shift_phase_according_to_height_map(input_field,height_map, wave_lengths, wavelength_to_refractive_index_func, thinlens_map=None):
        # print(input_field.size())
        delta_n = torch.Tensor(wavelength_to_refractive_index_func(wave_lengths) - 1).cuda()
        wave_numbers = torch.Tensor(2. * np.pi / wave_lengths).cuda()
        wave_numbers = wave_numbers.reshape([1, 1, 1, -1])
        phi = wave_numbers * delta_n * height_map
        phase_shifts = complex_exponent_torch(phi)  # to [bs,1024,1024,31]
        phase_shifts = torch.permute(phase_shifts, [0, 3, 1, 2])  # to [bs,31,1024,1024]
        phase_thinlens = torch.exp(1j*thinlens_map)  # to [bs,1024,1024,31]
        # input_field = tf.cast(input_field, tf.complex64)
        input_field = input_field.to(dtype=torch.complex64).cuda()
        # doe modulate
        # 应用 可训练的DOE 相位。
        shifted_field = torch.mul(input_field, phase_shifts)
        # lens modulate
        # 应用 固定的薄透镜 相位。
        shifted_field = torch.mul(phase_thinlens, shifted_field)

        return shifted_field

    def forward(self, inputs):
        if self.height_map_initializer is None:
             return self.modulate(input_field=inputs,
                                 preprocessed_height_map=self.preprocess_height_map(),
                                 height_tolerance=self.height_tolerance,
                                 wave_length_list=self.wave_length_list,
                                 wavelength_to_refractive_index_func=self.wavelength_to_refractive_index_func)
        else:
            return self.modulate(input_field=inputs,
                                 preprocessed_height_map=self.initial_heightmap,
                                 height_tolerance=self.height_tolerance,
                                 wave_length_list=self.wave_length_list,
                                 wavelength_to_refractive_index_func=self.wavelength_to_refractive_index_func)







