import torch
import torch.nn as nn
from optics.Camera import Camera
import numpy as np

class DOE_imaging_system(nn.Module):

    def __init__(self, doe_level = 16, quantization_height_base_phase = 2 * np.pi * 2.0,scene_depth_list = None,
                 input_wave_list = None, input_wave_number = None, height_base_start = None, height_base_end = None,
                doe_resolution = None, doe_pixel_size = 4e-6, doe_layer_type = "fixed-doe", sensor_responce_curve = None,
                doe_height_map_noise = 40e-9, doe_initializer =None, noise_sigma = None, sensor_scale = None,
                sensor_type = "rgb", sensor_distance = 50e-3, image_patch_size=None, lens_focal_length = None,
                reconstruction_network_type=None, doe_refractive_index_func = None,should_use_planar_incidence = False,
                network_optimizer_learning_rate_args=None, skip_optical_encoding = False,height_base_learnable = False,
                use_psf_fixed_camera=False,doe_rings_num=4, sensor_pixel_size=None,up_sample_rate=2, *args, **kwargs):
        super(DOE_imaging_system, self).__init__()
        
        self.skip_optical_encoding = skip_optical_encoding
        self.up_sample_rate = up_sample_rate
        self.scene_depth_list = scene_depth_list
        self.input_wave_list = input_wave_list
        self.input_wave_number = input_wave_number
        self.should_use_planar_incidence = should_use_planar_incidence
        self.lens_focal_length = lens_focal_length
        self.doe_level = doe_level
        self.quantization_height_base_phase = quantization_height_base_phase
        self.height_base_start = height_base_start
        self.height_base_end = height_base_end
        self.doe_resolution = doe_resolution
        self.doe_pixel_size = doe_pixel_size
        self.doe_layer_type = doe_layer_type
        self.doe_refractive_index_func = doe_refractive_index_func
        self.doe_height_map_noise = doe_height_map_noise
        self.doe_initializer = doe_initializer
        self.height_base_learnable = height_base_learnable
        self.doe_rings_num = doe_rings_num
        self.noise_sigma = noise_sigma
        self.sensor_type = sensor_type
        self.sensor_pixel_size = sensor_pixel_size
        self.sensor_responce_curve = sensor_responce_curve
        assert self.sensor_responce_curve is not None, 'No sensor responce curve!'
        self.sensor_scale = sensor_scale
        assert self.sensor_scale is not None, 'No sensor scale!'
        if self.sensor_type is not None:
            from optics.Sensor import Sensor
            self.sensor = Sensor(self.sensor_type, self.sensor_responce_curve)
        self.sensor_distance = sensor_distance

        self.image_patch_size = image_patch_size

        self.reconstruction_network_type = reconstruction_network_type
        if self.reconstruction_network_type is not None:
            # print(self.reconstruction_network_type == "res_block_u_net")
            if self.reconstruction_network_type == "res_block_u_net":
                from networks.networks import Res_Unet
                if self.sensor_type == "rgb":
                    print('Init reconstruction network')
                    self.reconstruction_network = Res_Unet(3,31).cuda()
                elif self.sensor_type == "grey":
                    self.reconstruction_network = Res_Unet(1,31).cuda()
            elif self.reconstruction_network_type == "MST++":
                from networks.MST_Plus_Plus import MST_Plus_Plus
                self.reconstruction_network = MST_Plus_Plus(stage=2).cuda()
            elif self.reconstruction_network_type == "PSSA":
                from networks.MST_PSAA import MST_PSSA
                self.reconstruction_network = MST_PSSA(stage=2).cuda()
            elif self.reconstruction_network_type == "MSTSS":
                from networks.MST_SS import EnhancedMST_Plus_Plus
                # 可以选择不同的注意力配置
                # attention_types = ['spectral_spatial', 'spectral_spatial']  # 编码器使用稀疏，瓶颈使用光谱-空间，解码器使用原始
                attention_types = ['sparse', 'sparse']  # 编码器使用稀疏，瓶颈使用光谱-空间，解码器使用原始
                # attention_types = ['sparse', 'spectral_spatial', 'original']  # 编码器使用稀疏，瓶颈使用光谱-空间，解码器使用原始
                self.reconstruction_network = EnhancedMST_Plus_Plus(stage=2, attention_types=attention_types).cuda()
            elif self.reconstruction_network_type == "MST_adap":
                from networks.MST_adap_SS import SpectralFocusedMST_Plus_Plus
                # 光谱专注版本，更多计算力用于光谱重建
                self.reconstruction_network = SpectralFocusedMST_Plus_Plus(stage=2, spectral_heads_ratio=1,
                                                                           spatial_type='minimal').cuda()

            else:
                self.reconstruction_network = None

        
        doe_general_args = {
                    "doe_level": self.doe_level,
                    "ps":self.doe_pixel_size,
                    "doe_resolution": self.doe_resolution[0],
                    "height_base_start": self.height_base_start,
                    "height_base_end": self.height_base_end,
                    "quantization_height_base_phase": self.quantization_height_base_phase,
                    "wave_length_list": self.input_wave_list,
                    "f": self.lens_focal_length,
                    "wavelength_to_refractive_index_func": self.doe_refractive_index_func,
                    "height_map_initializer": self.doe_initializer,
                    "height_tolerance": self.doe_height_map_noise,
                    "height_base_learnable": self.height_base_learnable,
                    "up_sample_rate": self.up_sample_rate,
                }
        if doe_layer_type == "Fixed-doe":
            from optics.diffractive_optical_element import FixedDOELayer
            self.doelayer = FixedDOELayer(**doe_general_args)
        elif doe_layer_type == "Sym-doe":
            from optics.diffractive_optical_element import SymmetricDOELayer
            self.doelayer = SymmetricDOELayer(**doe_general_args)
        elif doe_layer_type == "Sym-lens-doe":
            from optics.diffractive_optical_element import SymmetricDOEThinlensLayer
            self.doelayer = SymmetricDOEThinlensLayer(**doe_general_args)

        else:
            assert 1 == 0, 'Wrong DOE layer type'
        
        self.optical_system = Camera(doe_resolution = doe_resolution,
                                     sensor_resolution=(self.image_patch_size, self.image_patch_size),
                                     input_wave_list = self.input_wave_list,
                                     sensor_distance = self.sensor_distance,
                                     sensor = self.sensor,
                                     doe_pixel_size = self.doe_pixel_size,
                                     doe_layer = self.doelayer,
                                     input_wave_number = self.input_wave_number,
                                     scene_depth_list = self.scene_depth_list, 
                                     should_use_planar_incidence = self.should_use_planar_incidence,
                                     should_depth_dependent = False,
                                     noise_sigma = self.noise_sigma,
                                     sensor_scale = self.sensor_scale,
                                     sensor_pixel_size= self.sensor_pixel_size,
                                     up_sample_rate=up_sample_rate,
                                     )

    def forward(self, input):
        if not self.skip_optical_encoding:
            psfs, x = self.optical_system(input)
        else:
            x = input
            psfs = None

        if self.reconstruction_network is not None:
            reconstructed = self.reconstruction_network(x)
            return reconstructed, x, psfs
        else:
            return x