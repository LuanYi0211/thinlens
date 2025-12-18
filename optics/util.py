import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def auto_align_tensor(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    自动将张量 b 的 H/W 调整到与 a 相同，自动选择填充或裁剪
    :param a: 参考张量，形状为 (Batch_a, Channel_a,H_a, W_a)
    :param b: 待调整张量，形状为 (H_b, W_b, Batch_b, Channel_b)
    :return: 调整后的张量 b，形状为 (H_a, W_a, Batch_b, Channel_b)
    """
    _, _, h_a, w_a = a.shape
    h_b, w_b, batch_b, channel_b = b.shape

    # 转换为 PyTorch 默认维度 (Batch, Channel, H, W) 以方便操作
    b_pt = b.permute(2, 3, 0, 1)  # [Batch_b, Channel_b, H_b, W_b]

    # 调整高度
    if h_b != h_a:
        if h_b < h_a:
            # 高度不足时填充
            pad_h = h_a - h_b
            pad_top = pad_h // 2
            pad_bottom = pad_h - pad_top
            b_pt = F.pad(b_pt, (0, 0, pad_top, pad_bottom))  # (左, 右, 上, 下)
        else:
            # 高度超出时裁剪
            crop_top = (h_b - h_a) // 2
            b_pt = b_pt[:, :, crop_top:crop_top + h_a, :]

    # 调整宽度
    if w_b != w_a:
        if w_b < w_a:
            # 宽度不足时填充
            pad_w = w_a - w_b
            pad_left = pad_w // 2
            pad_right = pad_w - pad_left
            b_pt = F.pad(b_pt, (pad_left, pad_right, 0, 0))
        else:
            # 宽度超出时裁剪
            crop_left = (w_b - w_a) // 2
            b_pt = b_pt[:, :, :, crop_left:crop_left + w_a]
    b_pt = torch.div(b_pt, torch.sum(b_pt, dim=[2, 3], keepdim=True))
    # 恢复原始维度顺序 (H, W, Batch, Channel)
    b_aligned = b_pt.permute(2, 3, 0, 1)
    return b_aligned

def complex_exponent_torch(phase, dtype=torch.complex64, name='complex_exp'):
    # cos(phi) + sin(phi)j
    #tf.add函數为两个数相加
    return torch.add(torch.cos(phase), 1.j * torch.sin(phase))


def transpose_2d_fft(a_tensor, dtype=torch.complex64):
    #cast函数，实现数据格式的转换，转换成由两个32位浮点数组成的复数
    
    # a_tensor = torch.from_numpy(a_tensor)
    # print(a_tensor.dtype)
    a_tensor = a_tensor.to(torch.complex64)

    # print('a_tessor', torch.max(torch.abs(a_tensor)))
    
    # a_tensor_transp = tf.transpose(a=a_tensor, perm=[0, 3, 1, 2])
    a_fft2d = torch.fft.fft2(a_tensor)

    # print('a_fft2d', torch.max(torch.abs(a_fft2d)))
    # print('a_fft2d', torch.max(torch.abs(a_fft2d)))
    # a_fft2d = a_tensor.to(torch.complex64)
    # a_fft2d = tf.transpose(a=a_fft2d, perm=[0, 2, 3, 1])
    # print('a_fft2d', torch.max(torch.abs(a_fft2d)))
    return a_fft2d


def transpose_2d_ifft(a_tensor, dtype=torch.complex64):
    #transpose函数，交换数组的索引值，将原来的索引[0,1,2,3]变成[0,3,1,2]
    # a_tensor = torch.from_numpy(a_tensor)
    a_tensor = a_tensor.to(torch.complex64)
    # a_tensor = tf.transpose(a=a_tensor, perm=[0, 3, 1, 2])
    # a_tensor = tf.cast(a_tensor, tf.complex64)
    a_ifft2d_transp = torch.fft.ifft2(a_tensor)
    # a_ifft2d = tf.transpose(a=a_ifft2d_transp, perm=[0, 2, 3, 1])
    # a_ifft2d = a_ifft2d_transp.to(torch.complex64)
    return a_ifft2d_transp



def psf2otf(input_filter, output_size):
    # 确保input_filter是PyTorch张量
    input_filter = input_filter.to(torch.float32)
    device = input_filter.device

    fh, fw, _, _ = input_filter.shape

    if output_size[0] != fh or output_size[1] != fw:
        pad_h = output_size[0] - fh
        pad_w = output_size[1] - fw
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left

        padded = torch.nn.functional.pad(input_filter, (0, 0, 0, 0, pad_left, pad_right, pad_top, pad_bottom))
    else:
        padded = input_filter

    # 进行ifftshift
    padded = torch.fft.ifftshift(padded, dim=(0, 1))

    # 调整维度顺序以匹配fft2的要求
    tmp = padded.permute(2, 3, 0, 1)  # 将形状调整为[B, C, H, W]
    tmp = transpose_2d_fft(tmp)
    tmp = tmp.permute(2, 3, 0, 1)  # 恢复原始维度顺序

    return tmp


def image_convolve_with_psf(img, psf, otf=None, adjoint=False, img_shape=None):
    img = img.to(torch.float32)
    psf = psf.to(torch.float32)

    if img_shape is None:
        img_shape = img.shape
    psf_shape = psf.shape
    # # print(psf_shape)
    # # print(img_shape)
    #
    # circular = False

    # if psf_shape[0] != img_shape[2] or psf_shape[1] != img_shape[3]:
    #     pad_h = psf_shape[0] - img_shape[2]
    #     pad_w = psf_shape[1] - img_shape[3]
    #     pad_top = pad_h // 2
    #     pad_bottom = pad_h - pad_top
    #     pad_left = pad_w // 2
    #     pad_right = pad_w - pad_left
    #
    #     img = torch.nn.functional.pad(img, (pad_left, pad_right, pad_top, pad_bottom))
    #     img_shape = img.shape
    # else:
    #     circular = True
    psf = auto_align_tensor(img, psf)
    img_fft = transpose_2d_fft(img)

    # 由点扩散函数反映到光学传递函数，OTF = FFT(PSF)
    if otf is None:
        otf = psf2otf(psf, output_size=img_shape[2:4])

        otf = torch.permute(otf, [2, 3, 0, 1])

    otf = otf.to(torch.complex64)
    img_fft = img_fft.to(torch.complex64)
    # print(otf.size())
    # print(img_fft.size())

    if adjoint:
        result = transpose_2d_ifft(img_fft * torch.conj(otf))
    else:
        result = transpose_2d_ifft(img_fft * otf)

    result = torch.real(result).to(torch.float32)
    # if not circular:
    #     result = result[:, pad_top:-pad_bottom, pad_left:-pad_right, :]
    return result

def depth_dep_convolution(img, psfs, disc_depth_map):
    img = img.to(torch.float32)
    input_shape = img.shape.as_list()

    zeros_tensor = torch.zeros_like(img).to(torch.float32)
    #新建一个与给定的tensor类型大小一致的tensor，其所有元素为0
    disc_depth_map = torch.tile((disc_depth_map.to(torch.int16)),
                             multiples=[1, 1, 1, input_shape[3]])
    #tf.tile用来对张量进行扩展的，其特点是对当前张量内的数据进行一定规则的复制。具体看https://blog.csdn.net/tsyccnh/article/details/82459859
    blurred_imgs = []
    for depth_idx, psf in enumerate(psfs):
        #enumerate将一个可遍历的数据对象(如列表、元组或字符串)组合为一个索引序列，同时列出数据和数据下标
        #其中idx为索引，psf为索引对应的值
        
        psf = psf.to(torch.float32)
        condition = torch.equal(disc_depth_map, torch.Tensor(depth_idx))
        #tf.convert_to_tensor将python的数据类型（列表和矩阵）转换成TensorFlow可用的tensor数据类型
        #tf.equal是逐元素对比这两个矩阵或者向量的相等的元素，相等返还true，否则返还false
        blurred_img = image_convolve_with_psf(img, psf)
        blurred_imgs.append(np.where(condition, blurred_img, zeros_tensor))
        #append() 方法向列表末尾追加元素。
        #tf.where(input_tensor, a,b)对于张量a，如果input_tensor对应位置的元素为True，则张量a中的该位置处元素保留，反之由张量b中相应位置的元素来代替。

    result = np.reduce_sum(input_tensor=blurred_imgs, axis=0)
    #reduce_sum求和
    return result

