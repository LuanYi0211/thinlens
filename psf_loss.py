# import tensorflow as tf
import torch
from optics.sensor_parameter import SRF_BGR_31_CHANNEL_400_700_NM, SRF_BGR_31_CHANNEL_420_720_NM
import numpy as np

# inputsize: height * width * 1 * channel
# inputsize: 3 * channel
def psf_to_rgb(psf = None, sensor_responce_curve = None):
    assert psf is not None, 'residual similarity loss psf is None!'
    assert sensor_responce_curve is not None, 'residual similarity loss sensor_responce_curve is None!'
    psfs = psf
    channel_num = np.shape(sensor_responce_curve)[1]
    masked_response_function = torch.Tensor(np.array(sensor_responce_curve)).cuda()
    
    red_response = psfs * torch.reshape(masked_response_function[2,:], shape=[1, 1, 1, channel_num])
    # red_channel = torch.sum(red_response, dim=3, keepdims=True) / torch.sum(masked_response_function)

    green_response = psfs * torch.reshape(masked_response_function[1,:], shape=[1, 1, 1, channel_num])
    # green_channel = torch.sum(green_response, dim=3, keepdims=True) / torch.sum(masked_response_function)

    blue_response = psfs * torch.reshape(masked_response_function[0,:], shape=[1, 1, 1, channel_num])
    # blue_channel = torch.sum(blue_response, dim=3, keepdims=True) / torch.sum(masked_response_function)

    psf_rgb_image = torch.cat([red_response, green_response, blue_response], dim=2)

    # print(psf_rgb_image.size())
    # print(sensor_responce_curve.size())
    
    return psf_rgb_image

# inputsize: height * width * 1 * channel
def residual_similarity_loss(psf = None, altha = 20, spetral_correlation_weight = True): 
    assert psf is not None, 'residual similarity loss psf is None!'
    psf = psf / torch.max(psf)
    channel_lenth = int(psf.size()[-1])
    # print(channel_lenth)
    psf_mean = 0
    for i in range(channel_lenth):
        psf_gt = psf[:, :, :, i]
        j = i + 1
        while(j <= channel_lenth - 1):
            # psf_res = tf.reduce_mean(tf.abs(psf_gt -  psf[:, :, :, j]))
            psf_res = torch.mean(torch.abs(psf_gt -  psf[:, :, :, j]))
            if spetral_correlation_weight == True:
                psf_spetral_correlation_weight = ((j - i) / ((channel_lenth - i + 1) * (channel_lenth - i) * (0.5))) * (channel_lenth - i) 
            else:
                psf_spetral_correlation_weight = 1
            psf_mean += psf_res * psf_spetral_correlation_weight
            j = j + 1

    psf_loss = 1 / (1 + torch.exp(altha * psf_mean))
    return psf_loss

# inputsize: height * width * 1 * channel
def fisher_information_loss(psf = None, dx = 10*1e-9, std = 0.0001):
    assert psf is not None, 'residual similarity loss psf is None!'
    crlb = 0
    channel_lenth = int(psf.size()[-1])
    for i in range(channel_lenth-1):
        a = (psf[:,:,:,i] - psf[:,:,:,i+1]) / (dx * 1e9)
        b = a / (psf[:,:,:,i])
        a = torch.sum(a * b)
        crlb += a 
    crlb = 10/(crlb)
    # crlb = crlb / (1024 * 1024 * 31)
    return crlb
# import scipy.io as sio
# data = sio.loadmat('./cave_dataset_modulate_002_torch_without.mat')
# data = data['psf_torch']
# data = torch.Tensor(data)
# print(torch.max(data))
# data = data / torch.max(data)
# data = data.unsqueeze(2)
# print(residual_similarity_loss(data))