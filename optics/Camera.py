import torch
import torch.nn as nn
from .util import complex_exponent_torch, depth_dep_convolution, image_convolve_with_psf
import numpy as np
from .sensor_noise import gaussian_noise
from .propagation import FresnelPropagation
from torchvision import transforms
from  .propagation import AngularSpectrumMethod
import torch.nn.functional as F
class Camera(nn.Module):
    def __init__(self, doe_resolution, input_wave_list, sensor_distance, sensor_resolution, doe_pixel_size,
                 noise_sigma, sensor=None, doe_layer = None, input_wave_number=31,sensor_scale=None,up_sample_rate=2,
                 noise_model=gaussian_noise, depth_map=None, scene_depth_list=None, sensor_pixel_size=None,
                 should_use_planar_incidence=False, should_depth_dependent=False, name="camera"):
        super(Camera, self).__init__()
        # wave_resolution    doe_resolution (1024,1024)
        # wave_length_list   wave_length_list=constants.wave_length_list_400_700nm,
        # sensor_distance    50e-3
        # sensor_resolution   (self.image_patch_size, self.image_patch_size)
        # doe_pixel_size     4e-6
        # input_wave_number input_channel_num 31
        self.flag_depth_dependent = should_depth_dependent  # 决定使用单个PSF，还是多个深度PSF和深度图进行卷积
        self.sensor_doe_rate = (doe_pixel_size/up_sample_rate)/sensor_pixel_size    # 计算DOE像素（经过上采样后）与传感器像素的尺寸比例。这用于后续将高分辨率模拟的PSF缩放到传感器的分辨率。
        self.scene_depth_list = scene_depth_list

        self.up_sample_rate = up_sample_rate
        # depth_map 场景的深度图，可以用来生成深度
        self.depth_map = depth_map

        self.doe_resolution = doe_resolution
        
        self.doe_pixel_size = doe_pixel_size
        self.input_wave_list = input_wave_list
        
        self.doe_layer = doe_layer

        # doe孔径物理尺寸, 1024 * 4um
        self.aperture_physical_size = float(self.doe_resolution[0] * self.doe_pixel_size)

        # 场景距离
        self.sensor = sensor
        self.sensor_distance = sensor_distance
        self.sensor_scale = sensor_scale
        self.sensor_resolution = sensor_resolution
        if self.doe_resolution[0] != self.sensor_resolution[0]:
            self.should_resize_image_to_psf_size = True
        else:
            self.should_resize_image_to_psf_size = False
        # 传感器高斯噪声模型
        self.sensor_noise_model = noise_model
        self.noise_sigma = noise_sigma
        
        # 模拟的输入光场，即到达DOE之前的光
        if should_use_planar_incidence:
            # 生成一个均匀的平面波（模拟无限远处的物体）
            print('use planar incidence')
            # up sample
            self.simulated_incidence = planar_light([int(x * up_sample_rate) for x in doe_resolution])
            # print(torch.max(self.simulated_incidence[0]))
        else:
            # 模拟来自 scene_depth_list 中指定的一系列深度的点光源所发出的球面波。这用于计算不同深度的PSF。
            assert self.scene_depth_list is not None,'Depth_list is None'
            # up sample
            self.simulated_incidence = point_source_of_light_spherical_wave_field(scene_depth_list = self.scene_depth_list,
                                                                                  aperture_physical_size = self.aperture_physical_size,
                                                                                  doe_resolution = [int(x * up_sample_rate) for x in doe_resolution],
                                                                                  input_wave_list = self.input_wave_list)
            print('use point incidence')
            # print(torch.max(torch.abs(self.simulated_incidence[0])))

        # print()
        
    # 计算系统的点扩散函数 (PSF)
    def generate_psf(self, input_fields):
        assert self.doe_layer is not None, "The `doe_layer` is None."
        psfs = []
        # 遍历每个输入光场（即每个深度）
        for depth_idx, input_field in enumerate(input_fields):
            # Modulate with the DOE.
            # 光场通过DOE。doe_layer 可能会将一个相位（或高度）应用到复数光场上
            field_after_height_map = self.doe_layer(input_field)
            
            
            # print(field_after_height_map.size())
            
            # 应用一个圆形光圈，模拟光学系统的物理边界
            field = circular_aperture(field_after_height_map)
            
            # Propagate to sensor plane.这里的问题
            # sensor_incident_field = self.propagation(field)
            # 物理传播。使用角谱法 (ASM) 将光场从DOE平面传播 self.sensor_distance 的距离，到达传感器平面。
            sensor_incident_field = AngularSpectrumMethod(field,self.sensor_distance,self.input_wave_list,self.doe_pixel_size)
            # print(torch.max(torch.abs(sensor_incident_field)))

            # 计算传感器平面上的光强（复振幅的模长平方），这就是PSF。
            psf = get_intensities(sensor_incident_field)

            # print('psf max:',torch.max(psf))
            
            # Keep the energy sum of each channel to 1

            # print('psf max:',torch.max(psf))

            # 缩放。将高分辨率模拟的PSF（在DOE像素网格上）通过双线性插值缩放到传感器的像素网格
            psf_s = F.interpolate(
                psf,
                scale_factor=self.sensor_doe_rate,
                mode='bilinear',
                align_corners=False,
            )
            # 归一化。确保每个通道（波长）的PSF能量总和为1。
            psf_s = torch.div(psf_s, torch.sum(psf_s, dim=[2, 3], keepdim=True))

            # 调整张量的维度顺序，以匹配后续卷积操作的格式要求。
            transposed_psf = torch.permute(psf_s, [2, 3, 0, 1])
            #tf.transpose函数作用可以看https://zhuanlan.zhihu.com/p/61203757
            # Transpose to (height, width, batch=1, channels)
            psfs.append(transposed_psf)
        return psfs

    # 此函数模拟图像形成过程，即场景图像与PSF的卷积。
    def get_pre_sensor_image(self, input_img, psfs):
        depth_map = self.depth_map
        if self.flag_depth_dependent:
            # 根据 depth_map (深度图)，将 input_img 的不同区域与 psfs 列表中的相应深度的PSF进行卷积
            sensor_img = depth_dep_convolution(input_img, psfs, disc_depth_map=depth_map)
        else:
            # 它只使用 psfs[0] (第一个PSF) 与整个 input_img 进行标准卷积
            sensor_img = image_convolve_with_psf(input_img, psfs[0], otf=None, img_shape=None)

        # print('sensor_img Max value',sensor_img.dtype)
        # sensor_img = sensor_img.to(torch.float32)
        
        return sensor_img

    def get_psfs(self):
        psfs = self.generate_psf(input_fields=self.simulated_incidence)
        return psfs

    # 前向传播函数，是模型的入口点
    # 这里的 input 是指场景的“真值”图像（Ground Truth Image）
    def forward(self, input):
        assert self.simulated_incidence is not None, "Camera incidence is None. "
        psfs = self.generate_psf(input_fields=self.simulated_incidence)

        pre_sensor_image = self.get_pre_sensor_image(input_img=input, psfs=psfs)
        # print('Max value',pre_sensor_image.max())
        
        if self.noise_sigma is not None:
            pre_sensor_image = self.sensor_noise_model(image=pre_sensor_image, std_dev=self.noise_sigma) 
        
        # 看这里是否有问题

        if self.sensor is not None:
            sensor_image = self.sensor(pre_sensor_image)
        else:
            sensor_image = pre_sensor_image

        # if self.should_resize_image_to_psf_size:
        #     sensor_bilinear_interpolation=transforms.Resize(size = self.sensor_resolution, interpolation = transforms.InterpolationMode.BILINEAR)
        #     sensor_image=sensor_bilinear_interpolation(sensor_image)
        
        sensor_image = sensor_image * self.sensor_scale ## 5
        # print('sensor Max value',sensor_image.max())
        # print('generate finish')

        return psfs,sensor_image

# 圆形的二元掩码
# 其中 r < max_val 的地方为1，其他地方为0，形成一个圆形
# 最后将这个圆形掩码与输入光场相乘，遮挡住光圈外的光
def circular_aperture(input_field):
    input_shape = input_field.size()

    # 创建网格
    x = torch.arange(-input_shape[2] // 2, input_shape[2] // 2, dtype=torch.float64, device=input_field.device).view(1,
                                                                                                                     1,
                                                                                                                     -1,
                                                                                                                     1)
    y = torch.arange(-input_shape[3] // 2, input_shape[3] // 2, dtype=torch.float64, device=input_field.device).view(1,
                                                                                                                     1,
                                                                                                                     1,
                                                                                                                     -1)
    # 计算最大值
    max_val = torch.max(x)

    # 计算距离 r
    r = torch.sqrt(x ** 2 + y ** 2)

    # 创建 aperture
    aperture = (r < max_val).to(torch.float64).cuda()

    return aperture * input_field

# 生成一个平面波。只返回一个全为1的张量，代表振幅均匀、相位为0的平面光
def planar_light(doe_resolution): # wave_resolution 1024 1024
    return [torch.ones(doe_resolution, dtype=torch.float32)[None, None, :, :]] # 这里输出的是list，为后面的for做准备

# 生成来自不同深度的点光源的球面波。
def point_source_of_light_spherical_wave_field(scene_depth_list, aperture_physical_size, doe_resolution,
                                               input_wave_list, point_location=(0, 0)):
    # Ensure distances are a tensor for parallel processing
    # 获取所有深度。
    distances = torch.tensor(scene_depth_list, dtype=torch.float64) if scene_depth_list is not None else torch.tensor(
        [], dtype=torch.float64)

    # Set up the grid for the spatial coordinates (x, y) in parallel
    wave_res_n, wave_res_m = doe_resolution  # e.g., 1024, 1024
    # 创建DOE平面的物理坐标网格
    x, y = torch.meshgrid(
        torch.arange(-wave_res_n // 2, wave_res_n // 2, dtype=torch.float64),
        torch.arange(-wave_res_m // 2, wave_res_m // 2, dtype=torch.float64),
        indexing='ij'
    )
    x = x / wave_res_n * aperture_physical_size
    y = y / wave_res_m * aperture_physical_size

    x0, y0 = point_location
    squared_sum = (x - x0) ** 2 + (y - y0) ** 2

    # Prepare wave numbers for all input wavelengths
    # 计算不同波长对应的波数 $k = 2\pi / \lambda$。
    wave_nos = 2. * torch.pi / torch.tensor(input_wave_list, dtype=torch.float64)
    wave_nos = wave_nos.view(1, -1, 1, 1)  # Reshape for batch processing

    input_fields = []

    # Parallelize across distances using PyTorch's vectorized operations
    # 遍历每个深度
    for distance in distances:
        # 计算从点光源 (x0, y0, -distance) 到DOE平面上每一点 (x, y, 0) 的距离
        curvature = torch.sqrt(squared_sum + distance ** 2).unsqueeze(0).unsqueeze(
            0)  # Add batch and channel dimensions
        # 计算球面波的复振幅
        spherical_wavefront = complex_exponent_torch(phase=wave_nos * curvature)  # Vectorized phase computation
        input_fields.append(spherical_wavefront)

    return torch.stack(input_fields)  # Stack the fields into a single tensor for efficient GPU computation

# 计算光强
def get_intensities(input_field):
    # 根据物理定义，光强 $I$ 是复振幅 $U$ 的模长的平方：$I = |U|^2$。
    return torch.square(torch.abs(input_field))