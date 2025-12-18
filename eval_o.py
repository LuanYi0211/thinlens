import os
# os.environ['CUDA_VISIBLE_DEVICES']='1'
os.environ['CUDA_VISIBLE_DEVICES']='0' # when use 2 gpus, annotate this line; when use only 1 gpu, change this to the used gpu
from constants_parameter import wave_length_list_400_700nm, MATERIAL_REFRACTIVE_INDEX_FUNCS,wave_length_list_420_720nm
from optics.sensor_parameter import numpy_hyper_to_rgb_visiual
from model import DOE_imaging_system
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataloader.dataloader import Load_Training_dataset, Load_Testing_dataset
from metrics.metric import torch_psnr, torch_ssim
import scipy
import datetime
from utils import  gen_log


torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

real_data = True
skip_optical_encoding = real_data

real_data_path = './real_data/'
height = 2048 # 3456
width = 2048 # 4672

tag = 'FixedDOELayer'
task_discription = '4um_sym'
task_time = '/res_block_u_net/BFS_r1.8_b1.5_2025_01_14_11_02_03'
model_name = 'model_epoch_24.pth' #  104
checkpoints_path = './checkpoints/' + tag + '/' + task_discription + '/' + task_time
controlled_model_args_save_path = checkpoints_path + '/doe_params.json'
with open(controlled_model_args_save_path) as f:
    model_arg = json.load(f)



# input arg
scene_depth_list = model_arg['scene_depth_list'] 
input_wave_list_type = model_arg['input_wave_list_type']
if input_wave_list_type == "400_700_10":
    input_wave_list = wave_length_list_400_700nm
elif input_wave_list_type == "420_720_10":
    input_wave_list = wave_length_list_420_720nm
else:
    assert 1 == 0, 'Wrong input wave list'

input_wave_number = model_arg['input_wave_number']
if input_wave_number != len(input_wave_list):
    assert 1 == 0, 'Wrong input wave number'

should_use_planar_incidence = model_arg['should_use_planar_incidence']


# DOE arg
doe_resolution = model_arg['doe_resolution']
doe_pixel_size = model_arg['doe_pixel_size']
doe_layer_type = model_arg['doe_layer_type']
doe_material = model_arg['doe_material']
doe_refractive_index_func = MATERIAL_REFRACTIVE_INDEX_FUNCS[doe_material]
doe_height_map_noise = model_arg['doe_height_map_noise']
height_map_initializer = model_arg['doe_initializer']


# sensor arg
sensor_type = model_arg['sensor_type']
sensor_distance = model_arg['sensor_distance']
sensor_scale = model_arg['sensor_scale']
sensor_responce_curve_type = model_arg['sensor_responce_curve_type']
assert sensor_responce_curve_type != None, 'No sensor responce curve'
if sensor_responce_curve_type == "BFS_U3_200S7C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
elif sensor_responce_curve_type == "TS5MSGV_36M_C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
elif sensor_responce_curve_type == "BFS_U3_51S5C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import BFS_U3_51S5C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = BFS_U3_51S5C_BGR_31_CHANNEL_400_700NM
elif sensor_responce_curve_type == "GMAX3265_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import GMAX3265_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = GMAX3265_BGR_31_CHANNEL_400_700NM
else:
    assert 1 == 0, 'Wrong sensor responce curve'
noise_sigma = model_arg['noise_sigma'] # 0.0001
blue_ratio = model_arg['blue_ratio']
red_ratio = model_arg['red_ratio']


# train arg
# step_per_epoch = (1672) // batch_size 
image_patch_size = model_arg['image_patch_size']
reconstruction_network_type = model_arg['reconstruction_network_type']

# print(checkpoints_path)
save_path = './eval/'+ tag + '/' + task_discription + '/' + task_time
save_pred = True
if not os.path.exists(save_path):
    os.makedirs(save_path)
logger = gen_log(save_path)

# print(doe_resolution)
controlled_model_args = {
    "image_patch_size": image_patch_size,   # 图片尺寸
    "sensor_distance": sensor_distance,     # DOE距离传感器距离
    "doe_refractive_index_func": doe_refractive_index_func,           # DOE使用的材料，反映到光谱的折射率
    "doe_pixel_size": doe_pixel_size,       # 单个单元尺寸    
    "doe_resolution": doe_resolution,    # DOE的单元分辨率
    "input_wave_list" : input_wave_list,
    "input_wave_number": input_wave_number,                # 光谱分辨率
    "scene_depth_list": scene_depth_list,             # 场景深度
    "doe_layer_type": doe_layer_type,       # DOE层的类型？
    "doe_initializer": height_map_initializer, # DOE初始化
    "sensor_type": sensor_type,                   # 传感器类型，如rgb等
    "sensor_responce_curve": sensor_responce_curve,
    "sensor_scale": sensor_scale,
    "noise_sigma": noise_sigma,
    "reconstruction_network_type": reconstruction_network_type,
    "doe_height_map_noise": doe_height_map_noise,
    "should_use_planar_incidence":should_use_planar_incidence,
    "skip_optical_encoding":skip_optical_encoding,
    "red_ratio":red_ratio,
    "blue_ratio":blue_ratio
}

# print(sensor_type)

if real_data == True:
    controlled_model_args["skip_optical_encoding"] = True
    save_path = './eval/'+ tag + '/' + task_discription + '/' + task_time + '/real_data_pred/'
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    logger = gen_log(save_path)
else:
    controlled_model_args["skip_optical_encoding"] = False
    testing_dataset = Load_Testing_dataset("/data1/DOE_Traindata/CAVE_mat/test_for_sperate/")

device_ids = [0]
model = DOE_imaging_system(**controlled_model_args).cuda()
model = nn.DataParallel(model, device_ids = device_ids)
model.load_state_dict(torch.load(checkpoints_path + '/model_parameter/' + model_name))


def simulation_test(logger, save_pred):
    psnr_total = 0
    ssim_total = 0
    test_time = 0
    test_batch_size = 4
    gt = np.zeros((len(testing_dataset), 31, 512, 512), dtype=np.float32)
    pred = np.zeros((len(testing_dataset), 31, 512, 512), dtype=np.float32)
    batch_sam_num = len(testing_dataset) // test_batch_size
    for i in range(batch_sam_num):
        test_gt = np.zeros((test_batch_size, 31, 512, 512), dtype=np.float32)
        for j in range(test_batch_size):
            temp = np.squeeze(testing_dataset[i * test_batch_size + j])
            temp = temp.transpose((2, 0, 1))
            test_gt[j,:,:,:] = temp
            gt[i * test_batch_size + j, :,:,:] = temp
        gt_batch = torch.from_numpy(test_gt).cuda()
        model.eval()
        begin = time.time()
        with torch.no_grad():
            _, model_out = model(gt_batch)#bs,1,27,512,512
        end = time.time()
        pred[i * test_batch_size: (i + 1) * test_batch_size,:,:,:] = model_out.cpu().numpy()
        # print(model_out.size())
        # print(gt_batch.size())
        test_time += (end - begin)
        for k in range(test_batch_size):
            psnr = torch_psnr(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
            ssim = torch_ssim(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
            logger.info('===> Scene {}: psnr = {:.2f}, ssim = {:.3f}'.format((i * test_batch_size + k + 1), psnr, ssim))
            psnr_total += psnr
            ssim_total += ssim
    # for k in range(len(testing_dataset)):
    #     psnr = torch_psnr(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
    #     ssim = torch_ssim(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
    #     logger.info('===> Scene {}: psnr = {:.2f}, ssim = {:.3f}'.format((i * test_batch_size + k + 1), psnr, ssim))
            
        

    psnr_total = psnr_total / (len(testing_dataset))
    ssim_total = ssim_total / (len(testing_dataset))
    pred = pred.transpose((0, 2, 3, 1))
    gt = gt.transpose((0, 2, 3, 1))
    
    logger.info('===> Total {}: psnr = {:.2f}, ssim = {:.3f}, time: {:.2f}'.format(len(testing_dataset), psnr_total, ssim_total, test_time))
    model.train()

    if save_pred:
        scipy.io.savemat(save_path+ '/simu_pred.mat', {'truth':gt, 'pred': pred, 'psnr':psnr_total, 'ssim':ssim_total})

    return pred, gt, psnr_total, ssim_total


def real_data_test(logger, save_pred, height, width):
    import cv2
    # real_data_path = './real_data/For_eval/'
    png_list = os.listdir(real_data_path)
    png_list.sort()
    real_data = np.zeros((len(png_list), 3, height, width))
    for i in range(len(png_list)):
        png_path = real_data_path + png_list[i]
        image = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
        # print(image.max())
        image = image / 65535
        image = image.transpose((2, 0, 1))
        real_data[i,:,:,:] = image
    
    test_time = 0
    pred = np.zeros((1, 31, height, width), dtype=np.float32)
    test_gt = np.zeros((1, 3, height, width), dtype=np.float32)
    for i in range(len(png_list)):
        test_gt[0,:,:,:] = real_data[i,:,:,:]
        test_gt[:,[0,2],:,:] = test_gt[:,[2,0],:,:]
        gt_batch = torch.from_numpy(test_gt).cuda()
        model.eval()
        begin = time.time()
        with torch.no_grad():
            _, model_out = model(gt_batch) #bs,1,27,512,512
        end = time.time()
        pred = model_out.cpu().numpy()
        test_time += (end - begin)
        pred_rgb = numpy_hyper_to_rgb_visiual(pred)
        pred_rgb = pred_rgb / pred_rgb.max()
        pred = np.squeeze(pred.transpose((0,2,3,1)))
        pred_rgb = np.squeeze(pred_rgb.transpose((0,2,3,1)))
        # print(pred_rgb.max())

        if save_pred:
            scipy.io.savemat(save_path + png_list[i][:-4] +'.mat', {'pred': pred, 'rgb': pred_rgb})
            pred_rgb = pred_rgb[:,:,[2,1,0]] * 255.0
            cv2.imwrite(save_path + png_list[i][:-4] +".png", pred_rgb)
        print(png_list[i][:-4] + ' has been preded')
   
    model.train()
    logger.info('===> Total {}:  time: {:.2f}'.format(len(png_list), test_time))
    return pred


if __name__ == "__main__":

    size = 2048
    # width = 2048 # 4672
    # height = 2048 # 3456
    # print(height)
    if real_data:
        # print(save_path)
        pred = real_data_test(logger, save_pred, height, width)
    else:
        pred, gt, psnr_total, ssim_total = simulation_test(logger, True)