import numpy as np
import torch
import torch.nn as nn

from .util import transpose_2d_fft, transpose_2d_ifft, complex_exponent_torch

class Lens(nn.Module):
    def __init__(self, sensor_distance, doe_pixel_size, input_wave_list, padding_size, energy_penalty_mask_type=None):
        super().__init__()
        self.sensor_distance = sensor_distance
        self.input_wave_list = input_wave_list
        self.wave_nos = 2. * np.pi / input_wave_list
        self.doe_pixel_size = doe_pixel_size
        self.padding_size = padding_size[0]
        self.outside_sensor_boolean_mask = None
        self.energy_penalty_mask_type = energy_penalty_mask_type
        self.m_padding = None
        self.n_padding = None
        self.H = None

    def build_parameter(self):
        m_original = self.padding_size
        n_original = self.padding_size
        # batch_num, m_original, n_original, channel_num = input_shape
        # zero padding
        m_padding = m_original // 4
        n_padding = n_original // 4
        self_m_padding = m_padding
        self_n_padding = n_padding
        m_full = m_original + 2 * m_padding
        n_full = n_original + 2 * n_padding

        [x, y] = np.mgrid[-n_full // 2:n_full // 2, -m_full // 2:m_full // 2]

        # Spatial frequency
        fx = x / (self.doe_pixel_size * n_full)  # max frequency = 1/(2*pixel_size)
        fy = y / (self.doe_pixel_size * m_full)

        fx = torch.Tensor(fx)
        fy = torch.Tensor(fy)

        fx = torch.fft.ifftshift(fx)
        fy = torch.fft.ifftshift(fy)
        # print(fx.size())
        # 这里的两个维度要改
        fx = fx[None, None, :, :]
        fy = fy[None, None, :, :]

        squared_sum = torch.square(fx) + torch.square(fy)

        input_wave_list = torch.Tensor(self.input_wave_list)

        squared_sum = torch.permute(squared_sum, [0, 2, 3, 1])

        constant_exponent_part = (2 * np.pi / input_wave_list + input_wave_list * np.pi * -1. * squared_sum).to(
            torch.float64)
        # constant_exponent_part = (input_wave_list * np.pi * -1. * squared_sum).to(torch.float64)

        constant_exponent_part = torch.permute(constant_exponent_part, [0, 3, 1, 2])

        # constant_exponent_part = torch.mul((input_wave_list * np.pi * -1.), squared_sum).to(torch.float64)
        self_H = complex_exponent_torch(phase=self.sensor_distance * constant_exponent_part,
                                        dtype=torch.complex64, name='fresnel_kernel').cuda()
        return self_m_padding, self_n_padding, self_H

    def _propagate(self, input_field):
        # 这里做了更改
        # input_field = input_field.cpu()
        # padded_input_field = np.pad(array=input_field,
        # pad_width=[[0, 0], [0, 0], [self.m_padding, self.m_padding],
        #   [self.n_padding, self.n_padding]])
        # padded_input_field = torch.from_numpy(padded_input_field).cuda()
        padding = nn.ZeroPad2d((self.n_padding, self.n_padding, self.m_padding, self.m_padding))
        padded_input_field = padding(input_field)
        fourier_padded_input_field = transpose_2d_fft(padded_input_field)

        # print('fourier_padded_input_field',fourier_padded_input_field.device)
        # print('self.H',self.H.device)
        # 使用torch.meshgrid代替
        output_field = transpose_2d_ifft(fourier_padded_input_field * self.H)

        return output_field[:, :, self.m_padding:-self.m_padding, self.n_padding:-self.n_padding]

    def forward(self, inputs):  # 这里生成H参数应当改写程一个已有过程？这样可以不参与迭代
        self.m_padding, self.n_padding, self.H = self.build_parameter()
        return self._propagate(input_field=inputs)