from constants_parameter import SRF_GS3_U3_41S4C_BGR_31_CHANNEL_400_700NM, \
    SRF_GS3_U3_41S4C_BGR_31_CHANNEL_420_720NM, SRF_SAPPHIRE_S25A30CL_GRAY_31_CHANNEL_400_700NM, \
    SRF_MOCK_BGR_31_CHANNEL_400_700NM, BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM, BFS_U3_51S5C_BGR_31_CHANNEL_400_700NM

import torch
import torch.nn
import numpy as np
# 更改相机的响应参数
# SRF_BGR_31_CHANNEL_400_700_NM = SRF_GS3_U3_41S4C_BGR_31_CHANNEL_400_700NM  
# SRF_BGR_31_CHANNEL_400_700_NM = BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
SRF_BGR_31_CHANNEL_400_700_NM = BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
SRF_BGR_31_CHANNEL_420_720_NM = SRF_GS3_U3_41S4C_BGR_31_CHANNEL_420_720NM
SRF_GRAY_31_CHANNEL_400_700_NM = SRF_SAPPHIRE_S25A30CL_GRAY_31_CHANNEL_400_700NM


def broadcast_2d_height_width_tensor_to_4d_with_single_batch_and_channel(tensor_2d):
    return tf.expand_dims(tf.expand_dims(tensor_2d, axis=0), axis=-1)


def mask_and_reshape(tensor, mask, half_height, half_width):
    tensor = tf.boolean_mask(tensor, mask)
    tensor = tf.reshape(tensor, [half_height, half_width, 1, -1])  # h, w, 1, b
    return tensor


def inverse_simulated_gray_channel_camera_spectral_response_function(input_gray_image):
    channel_num = 31
    gray_channel_expanded = tf.repeat(input_gray_image, repeats=channel_num, axis=-1)
    gray_channel_expanded = gray_channel_expanded * tf.reduce_sum(SRF_GRAY_31_CHANNEL_400_700_NM) / SRF_GRAY_31_CHANNEL_400_700_NM
    return gray_channel_expanded



def simulated_gray_camara_spectral_response_function(hyper_spectral_image, sensor_responce_curve):
    channel_num = 31
    gray_responses = torch.Tensor(np.array(sensor_responce_curve)).cuda()
    gray_channel = hyper_spectral_image * torch.reshape(gray_responses, shape=[1, channel_num, 1, 1]) 
    # gray_responses = gray_responses * hyper_spectral_image
    return torch.sum(gray_channel, dim=1, keepdims=True) / torch.sum(gray_responses)


def simulated_rgb_camera_spectral_response_function(hyper_spectral_image, sensor_responce_curve, blue_ratio=3.5,
                                                    red_ratio=1.1):
    channel_num = 31
    bs, channel_num, height, width = hyper_spectral_image.size()
    masked_response_function = torch.Tensor(np.array(sensor_responce_curve)).cuda()
    norm_sample = torch.sum(masked_response_function[2, :]) * red_ratio + torch.sum(
        masked_response_function[1, :]) * 1.0 + torch.sum(masked_response_function[0, :]) * blue_ratio
    # Red
    red_response = hyper_spectral_image * torch.reshape(masked_response_function[2, :], shape=[1, channel_num, 1, 1])
    # red_channel = torch.sum(red_response, dim=1, keepdims=True) / torch.sum(masked_response_function[2])
    red_channel = (torch.sum(red_response, dim=1, keepdims=True) * red_ratio) / norm_sample

    # Green
    green_response = hyper_spectral_image * torch.reshape(masked_response_function[1, :], shape=[1, channel_num, 1, 1])
    # green_channel = torch.sum(green_response, dim=1, keepdims=True) / torch.sum(masked_response_function[1])
    green_channel = (torch.sum(green_response, dim=1, keepdims=True)) / norm_sample

    # Blue
    blue_response = hyper_spectral_image * torch.reshape(masked_response_function[0, :], shape=[1, channel_num, 1, 1])
    # blue_channel = torch.sum(blue_response, dim=1, keepdims=True) / torch.sum(masked_response_function[0])
    blue_channel = (torch.sum(blue_response, dim=1, keepdims=True) * blue_ratio) / norm_sample

    # Stack RGB channels
    rgb_image = torch.cat([red_channel, green_channel, blue_channel], dim=1)
    # print(rgb_image.size())
    # Shape=(batch, height, width, 3)
    return rgb_image


def simulated_rgb_camera_spectral_response_function_for_visualization(hyper_spectral_image):
    channel_num = 31
    masked_response_function = SRF_MOCK_BGR_31_CHANNEL_400_700NM
    red_response = hyper_spectral_image * torch.reshape(masked_response_function[2], shape=[1, channel_num, 1, 1])
    red_channel = torch.sum(red_response, dim=1) / torch.sum(masked_response_function[2])
    green_response = hyper_spectral_image * torch.reshape(masked_response_function[1], shape=[1, channel_num, 1, 1])
    green_channel = torch.sum(green_response, dim=1) / torch.sum(masked_response_function[1])
    blue_response = hyper_spectral_image * torch.reshape(masked_response_function[0], shape=[1, channel_num, 1, 1])
    blue_channel = torch.sum(blue_response, dim=1) / torch.sum(masked_response_function[0])
    rgb_image = torch.cat([red_channel, green_channel, blue_channel], dim=1)
    # Shape=(batch, height, width, 3)
    return rgb_image


def numpy_hyper_to_rgb_visiual(hyper_spectral_image):
    channel_num = 31
    masked_response_function = np.array(SRF_BGR_31_CHANNEL_400_700_NM)
    # print(masked_response_function.size())

    # Red
    red_response = hyper_spectral_image * np.reshape(masked_response_function[2, :], (1, channel_num, 1, 1))
    red_channel = np.sum(red_response, axis=1, keepdims=True) / np.sum(masked_response_function[2])

    # Green
    green_response = hyper_spectral_image * np.reshape(masked_response_function[1, :], (1, channel_num, 1, 1))
    green_channel = np.sum(green_response, axis=1, keepdims=True) / np.sum(masked_response_function[1])

    # Blue
    blue_response = hyper_spectral_image * np.reshape(masked_response_function[0, :], (1, channel_num, 1, 1))
    blue_channel = np.sum(blue_response, axis=1, keepdims=True) / np.sum(masked_response_function[0])

    # Stack RGB channels
    rgb_image = np.concatenate([red_channel, green_channel, blue_channel], axis=1)
    # rgb_image = rgb_image / rgb_image.max()
    # print(rgb_image.max())
    # Shape=(batch, height, width, 3)
    return rgb_image


SRF_MAP = {
    'gray': simulated_gray_camara_spectral_response_function,
    'rgb': simulated_rgb_camera_spectral_response_function,
    'rgb_inverse': simulated_rgb_camera_spectral_response_function
}

SRF_OUTPUT_SIZE_LAMBDA = {
    "rgb": lambda p: (p, p, 3),
    "gray": lambda p: (p, p, 1),
    "rgb_inverse": lambda p: (p, p, 3)
}
