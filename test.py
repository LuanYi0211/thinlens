import torch
import torch.nn as nn
import numpy as np
from constants_parameter import wave_length_list_400_700nm, MATERIAL_REFRACTIVE_INDEX_FUNCS
from optics.sensor_noise import gaussian_noise
import scipy.io as sio
from optics.sensor_parameter import SRF_OUTPUT_SIZE_LAMBDA
from optics.Camera import Camera
import h5py
import torch.nn.functional as F

from dataloader.dataloader import load_512_hyper_dataset
from torch.utils.data import DataLoader

import os
import cv2
from dataloader.dataloader import crop_512_patches_from_dataset, Load_Training_dataset



from optics.sensor_parameter import BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
print(np.shape(BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM)[1])
# noise = torch.normal(mean = 0.5, std = 1, size = (3,3))

# temp_mat = h5py.File('/data1/DOE_Traindata/CAVE_mat/train/cave_doe_scene_001.mat')["rad"]
# temp_mat = np.array(temp_mat)
# temp_mat = temp_mat[:, :, :]
# temp_mat = temp_mat / 65535
# temp_mat = temp_mat.transpose((1, 2, 0)) # 1024 1024 31
# temp_mat = temp_mat[None, :, :, :]
# print(temp_mat.shape)
# temp_mat = cv2.resize(temp_mat, (1, 512, 512, 31), interpolation=cv2.INTER_LINEAR) # 512 512 31
# print(temp_mat.shape)


# weight_height_map = nn.Parameter(torch.ones((1024, 1024)) * 0.001, requires_grad = True)
# print(torch.max(weight_height_map))
# weight_height_map = weight_height_map / torch.max(weight_height_map)
# print(torch.max(weight_height_map))
# print(torch.round((weight_height_map + 1) * 0.5 * 15))


# training_dataset = Load_Training_dataset("/data1/DOE_Traindata/CAVE_mat/dataloader_test/")
# data_batch = crop_512_patches_from_dataset(dataset = training_dataset, batch_size = 4)
# print(data_batch.size())
# data_batch = data_batch.numpy()
# data_batch = data_batch.transpose((0, 2, 3, 1))
# sio.savemat('/data1/DOE_Traindata/CAVE_mat/data_batch.mat', {'data_batch':data_batch})
# print('saved')
# assert 1 == 0,'stop!'

# bilinear_interpolation=transforms.Resize(size = [512, 512], interpolation = transforms.InterpolationMode.BILINEAR)

# print('loading dataset')
# training_dataset = load_512_hyper_dataset("/data1/DOE_Traindata/CAVE_mat/dataloader_test")
# train_dataloader = DataLoader(dataset=training_dataset, batch_size=4, shuffle=True, num_workers=0, drop_last=True)

# for data in train_dataloader:
#     imgs = data
#     print(imgs.shape)
# resize_dateset_in_first_sample = np.random.randint(0, 2)
# print(resize_dateset_in_first_sample)

# x = torch.tensor(range(1,3))
# y = torch.tensor([4, 5, 6])


# x, y = torch.meshgrid(x, y)
# # print(x)
# # print(y)



# b = torch.Tensor([[5,2,-1,-3],[0,3,1,-1],[0,3,1,2],[0,3,1,-1]])
# print(b.size())
# b = b.unsqueeze(0).unsqueeze(0)
# print(b)
# padding = nn.ZeroPad2d((2,0,2,2))
# print(padding(b).size())
# padding = padding(b).numpy()
# print(padding)



# np_b = np.array([[5,2,-1,-3],[0,3,1,-1],[0,3,1,2],[0,3,1,-1]]) 
# np_b = np_b[None, None, :,:]
# print(np_b)
# padded_input_field = np.pad(array=np_b,
#                                     pad_width=[[0, 0], [0, 0], [2, 2],
#                                               [2, 0]])
# print(padded_input_field)
# print((padded_input_field == padding).all())




# b = torch.Tensor([[5,2,-1,-3],[0,3,1,-1],[0,3,1,2],[0,3,1,-1]])
# c = torch.Tensor([[1,2,-1,-3],[0,3,1,-3],[0,3,1,-1],[0,3,0,-1]])
# mae = F.l1_loss(b,c)
# print(mae)
# mse = torch.nn.MSELoss()
# print(mse(b, c))


# input arg
scene_depth_list = [1] 
input_wave_list = wave_length_list_400_700nm
input_wave_number = len(input_wave_list)

# DOE arg
doe_level = int(16)
doe_resolution = 1024
doe_pixel_size = 4e-6
doe_layer_type = "fixed-doe"
doe_material = 'SK1300'
doe_refractive_index_func = MATERIAL_REFRACTIVE_INDEX_FUNCS[doe_material]
doe_height_map_noise = 0 #40e-9
height_map_initializer = './height_map_initializer/diffracted_rotation_2wings_1.3alpha.mat'

# sensor arg
sensor_type = "rgb"
sensor_distance = 50e-3

# train arg
tag = 'Fixed_DOE'
batch_size = 4
step_per_epoch = (1672) // batch_size 
image_patch_size = 512
network_input_size = SRF_OUTPUT_SIZE_LAMBDA[sensor_type](image_patch_size) # 输出(size,size,3)或(size,size,1)
reconstruction_network_type = "res_block_u_net",
dataset_name = "CAVE1024-MAT"
loss_type = 'mae'


controlled_model_args = {
    "image_patch_size": image_patch_size,   # 图片尺寸
    "sensor_distance": sensor_distance,     # DOE距离传感器距离
    "doe_refractive_index_func": doe_refractive_index_func,           # DOE使用的材料，反映到光谱的折射率
    "doe_pixel_size": doe_pixel_size,       # 单个单元尺寸    
    "doe_resolution": (doe_resolution, doe_resolution),    # DOE的单元分辨率
    "input_wave_list" : input_wave_list,
    "input_wave_number": input_wave_number,                # 光谱分辨率
    "scene_depth_list": scene_depth_list,             # 场景深度
    "doe_layer_type": doe_layer_type,       # DOE层的类型？
    "doe_initializer": height_map_initializer, # DOE初始化
    "sensor_type": sensor_type,                   # 传感器类型，如rgb等
    "doe_height_map_noise": doe_height_map_noise
}


# b = torch.Tensor([[1,2,-1,-3],[0,3,1,-1],[0,3,1,-1],[0,3,1,-1]])





# b = torch.Tensor(2, 3).uniform_(-40e-9, +40e-9)
# d = torch.Tensor(2, 3).uniform_(-0.5, +0.5)
# c = a + d
# a = np.ones([3])
# a = torch.Tensor(a).to(dtype=torch.complex64)
# phase = [0.25 * np.pi]

# a = torch.normal(mean=0,std=0.001,size = (2,3))

# height_map_initializer = './height_map_initializer/diffracted_rotation_2wings_1.3alpha.mat'
# model = FixedDOELayer(wave_length_list = wave_length_list_400_700nm, 
#                   wavelength_to_refractive_index_func = MATERIAL_REFRACTIVE_INDEX_FUNCS, 
#                   height_map_initializer = height_map_initializer,
#                   height_tolerance = 40e-9)

# height_map = (model.preprocess_height_map().numpy()) * 1e6
# sio.savemat('height_map.mat', {'height_map':height_map})
# b = torch.Tensor([[1,2,-1,-3,-5,0],[0,3,1,-1,-3,-5,],[0,3,1,-1,-3,-5,],[0,3,1,-1,-3,-5,]])
# input_wave_list_test = input_wave_list.reshape([1, -1, 1, 1])
# input_wave_list_test = torch.Tensor(input_wave_list_test)
# print(input_wave_list_test.size())


hyper = h5py.File('/data1/DOE_Traindata/CAVE_mat/train/cave_doe_scene_002.mat')["rad"]
hyper = np.array(hyper)
hyper = hyper / 65535
processed_data = np.zeros((4, 31, 512, 512), dtype=np.float32)
processed_data[0,:,:,:] = hyper[:,0:512, 0:512]
processed_data[1,:,:,:] = hyper[:,0:512, 0+512:512+512]
processed_data[2,:,:,:] = hyper[:,0+512:512+512, 0:512]
processed_data[3,:,:,:] = hyper[:,0+512:512+512, 0+512:512+512]

hyper = torch.Tensor(processed_data)
hyper = hyper.cuda()
# print(hyper.size())



from optics.Sensor import Sensor
sensor = Sensor(srf_type=sensor_type)

from optics.diffractive_optical_element import FixedDOELayer
doe_layer = FixedDOELayer(wave_length_list = input_wave_list, 
                              wavelength_to_refractive_index_func = doe_refractive_index_func, 
                              height_map_initializer = height_map_initializer,
                              height_tolerance = doe_height_map_noise)


optical_system = Camera(doe_resolution = (doe_resolution, doe_resolution),
                        input_wave_list = input_wave_list,
                        sensor_distance = sensor_distance,
                        sensor_resolution = (image_patch_size, image_patch_size),
                        sensor = sensor,
                        doe_pixel_size = doe_pixel_size,
                        doe_layer = doe_layer,
                        input_wave_number = 31,
                        scene_depth_list = scene_depth_list, 
                        should_use_planar_incidence = True,
                        should_depth_dependent = False,
                        noise_sigma = 0).cuda()
# hyper = hyper.expand(2, 31, 512, 512)
# print('hyper size', hyper.size())
# from networks.networks import Unet_3d
# reconstruction_network = Unet_3d(1,1).cuda()
# output_reconstruction_network = reconstruction_network(hyper)
# print(output_reconstruction_network.size())

print('finish init')
# print(hyper.max())

psfs, output_image_from_sensor = optical_system(hyper)
# print(psfs[0].size())
output_image_from_sensor = torch.permute(output_image_from_sensor, [0,2,3,1])
output_image_from_sensor = output_image_from_sensor.cpu().numpy()
processed_data = processed_data.transpose((0,2,3,1))
# print(psfs[0].size())
psf = torch.permute(psfs[0], [2,0,1,3])
# print(psf.max())

from fisher_information_loss import fisher_information_loss
CRLB = fisher_information_loss(psf, 10*1e-9, 0.0001)
print(CRLB)

psf = psf.cpu().numpy()
psf_min = psf.min()
psf = psf - psf_min
psf = psf / (psf.max())
psf = np.squeeze(psf)

sio.savemat('./cave_dataset_modulate_002_torch.mat',{'hyper_torch':processed_data, 'image_torch':output_image_from_sensor, 'psf_torch':psf})


# from optics.sensor_parameter import simulated_rgb_camera_spectral_response_function

# image_hyper = simulated_rgb_camera_spectral_response_function(hyper)

# hyper = torch.permute(hyper,[0,2,3,1])
# image_hyper = torch.permute(image_hyper,[0,2,3,1])
# hyper = hyper.numpy()
# image_hyper = image_hyper.numpy()

# sio.savemat('/home/mjy/DOE_code/Fixed_DOE/cave_dataset_001.mat',{'hyper':hyper, 'image':image_hyper})

# a = torch.ones(1, 3)

# squared_sum = np.float64(np.square(a))

# padded_input_field = np.pad(array=squared_sum,
#                                     pad_width=[[0, 0], [1, 0]])


# b = torch.Tensor([[1,2,-1,0],[0,-1,-3,-5],[0,-1,-3,-5],[0,3,-3,-5]])
# b = b.unsqueeze(0).unsqueeze(2).to(torch.complex64)

# print(b)
# print(torch.fft.ifftshift(b, dim = [1,2]))
# c = torch.fft.fft2(b)
# c = torch.fft.ifft2(c)


# print(b)
# print(c)
# c = torch.sum(b, dim = [2,3], keepdim=True)
# c = torch.div(b, c)
# print(c)
# d = c = torch.sum(c)
# print(d)

# print(model.preprocess_height_map())






