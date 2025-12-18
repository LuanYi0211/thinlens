import numpy as np
import torch
import torch.nn as nn

from .util import transpose_2d_fft, transpose_2d_ifft, complex_exponent_torch
from torch.fft import fft2, fftshift, ifft2, ifftshift
import torch.nn.functional as F

class FresnelPropagation(nn.Module):
    def __init__(self, sensor_distance, doe_pixel_size, input_wave_list, padding_size, energy_penalty_mask_type=None):
        super().__init__()
        self.sensor_distance = sensor_distance
        self.input_wave_list = torch.Tensor(input_wave_list).cuda()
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

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 自动适配设备

        x = torch.arange(-n_full // 2, n_full // 2, dtype=torch.float32, device=device)
        y = torch.arange(-m_full // 2, m_full // 2, dtype=torch.float32, device=device)

        # 生成网格（与 np.mgrid 行为一致，使用 indexing='ij'）
        x_grid, y_grid = torch.meshgrid(x, y, indexing="ij")

        # 计算空间频率（直接基于 Tensor 计算，无需 CPU-GPU 拷贝）
        fx = x_grid / (self.doe_pixel_size * n_full)
        fy = y_grid / (self.doe_pixel_size * m_full)

        fx = torch.fft.ifftshift(fx)
        fy = torch.fft.ifftshift(fy)

        # print(fx.size())
        # 这里的两个维度要改
        fx = fx[None, None, :, :]
        fy = fy[None, None, :, :]

        squared_sum = torch.square(fx) + torch.square(fy)
        
        input_wave_list = self.input_wave_list
        
        
        squared_sum = torch.permute(squared_sum, [0,2,3,1])

        
        constant_exponent_part = (2 * torch.pi / input_wave_list + input_wave_list * torch.pi * -1. * squared_sum).to(torch.float64)
        # constant_exponent_part = (input_wave_list * np.pi * -1. * squared_sum).to(torch.float64)
        
        constant_exponent_part = torch.permute(constant_exponent_part, [0,3,1,2])
        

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


        return output_field[ :, :, self.m_padding:-self.m_padding, self.n_padding:-self.n_padding]

    def forward(self, inputs): # 这里生成H参数应当改写程一个已有过程？这样可以不参与迭代
        self.m_padding, self.n_padding, self.H = self.build_parameter()
        return self._propagate(input_field = inputs)

def AngularSpectrumMethod(u, z, wvln, ps, n=1.0, padding=True):
    """Angular spectrum method.

    Reference:
        [1] https://github.com/kaanaksit/odak/blob/master/odak/wave/classical.py#L293
        [2] https://blog.csdn.net/zhenpixiaoyang/article/details/111569495

    Args:
        u (tesor): complex field, shape [H, W] or [B, 1, H, W]
        z (float): propagation distance in [m]
        wvln (float): wavelength in [m]
        ps (float): pixel size in [m]
        n (float): refractive index
        padding (bool): padding or not

    Returns:
        u: complex field, shape [H, W] or [B, 1, H, W]
    """

    wvln_m = torch.from_numpy(wvln).view(1,31,1,1).cuda()
    k = 2 * n * torch.pi / wvln_m  # [m]-1

    # Shape
    if len(u.shape) == 2:
        Horg, Worg = u.shape
    elif len(u.shape) == 4:
        B, C, Horg, Worg = u.shape
        if isinstance(z, torch.Tensor):
            z = z.unsqueeze(0).unsqueeze(0)

    # Padding
    if padding:
        Wpad, Hpad = Worg // 2, Horg // 2
        Wimg, Himg = Worg + 2 * Wpad, Horg + 2 * Hpad
        u = F.pad(u, (Wpad, Wpad, Hpad, Hpad), mode="constant", value=0)
    else:
        Wimg, Himg = Worg, Horg

    # Propagation with angular spectrum method
    fx, fy = torch.meshgrid(
        torch.linspace(-0.5 / ps, 0.5 / ps, Wimg, device=u.device),
        torch.linspace(0.5 / ps, -0.5 / ps, Himg, device=u.device),
        indexing="xy",
    )
    square_root = torch.sqrt(1 - wvln_m**2 * (fx**2 + fy**2))
    H = torch.exp(1j * k * z * square_root)
    H = fftshift(H)

    # https://pytorch.org/docs/stable/generated/torch.fft.fftshift.html#torch.fft.fftshift
    u = ifftshift(ifft2(fft2(fftshift(u)) * H))

    # Remove padding
    if padding:
        u = u[..., Wpad:-Wpad, Hpad:-Hpad]

    del fx, fy
    return u