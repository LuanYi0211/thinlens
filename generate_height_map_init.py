################################################
##   Created by Ma Jingyue on 2024.01.09      ##
## Last modified by Ma Jingyue on 2024.01.19  ##
################################################
import os
# os.environ['CUDA_VISIBLE_DEVICES']='1'
os.environ['CUDA_VISIBLE_DEVICES']='0' # when use 2 gpus, annotate this line; when use only 1 gpu, change this to the used gpu
from constants_parameter import wave_length_list_400_700nm, wave_length_list_420_720nm, MATERIAL_REFRACTIVE_INDEX_FUNCS
from optics.sensor_parameter import SRF_OUTPUT_SIZE_LAMBDA
from model import DOE_imaging_system
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataloader.dataloader import crop_512_patches_from_dataset, Load_Training_dataset, Load_Testing_dataset
# import dataloader.dataloader
from torch.utils.data import DataLoader
from metrics.metric import torch_psnr, torch_ssim
from psf_loss import residual_similarity_loss, fisher_information_loss, psf_to_rgb
import scipy
import datetime
from utils import time2file_name, gen_log
# from fisher_information_loss import fisher_information_loss


torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


skip_optical_encoding = False
# input arg
scene_depth_list = [1] 
input_wave_list_type = "400_700_10"
if input_wave_list_type == "400_700_10":
    input_wave_list = wave_length_list_400_700nm
elif input_wave_list_type == "420_720_10":
    input_wave_list = wave_length_list_420_720nm
else:
    assert 1 == 0,'Wrong wave list'
input_wave_number = len(input_wave_list)
should_use_planar_incidence = False

# DOE arg
doe_level = int(16)
doe_sperate_num = 31
doe_resolution = (1024, 1024)
doe_pixel_size = 5e-6
doe_layer_type = "Sperate-doe"
doe_material = 'SK1300'
doe_refractive_index_func = MATERIAL_REFRACTIVE_INDEX_FUNCS[doe_material]
doe_height_map_noise = 80e-9 #40e-9
height_map_initializer = './height_map_initializer/height_map_save_40nmnoise_final.mat'
height_base_learnable = True

# sensor arg
sensor_type = "rgb"
sensor_distance = 50e-3
sensor_scale = 3.5
sensor_responce_curve_type = "BFS_U3_200S7C_BGR"
if sensor_responce_curve_type == "BFS_U3_200S7C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
elif sensor_responce_curve_type == "TS5MSGV_36M_C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
else:
    assert 1 == 0, 'Wrong sensor responce curve'
noise_sigma = 0.005 #0.0001

# train arg
tag = 'SperateDOELayer'
task_discription = '31wings_5um_0.01_0.001_learnablephase_no_regularization'
epoch = 150 #100
batch_size = 8 # 8 or 16
learning_rate_of_imaging_system = 0.01 # 0.01
learning_rate_of_network = 0.001
learning_rate_decay_rate = 0.8
learning_rate_decay_period_epoch = 10 # 45
# step_per_epoch = (1672) // batch_size 
epoch_sam_num = 1800 #1800 3600
step_per_epoch = epoch_sam_num // batch_size 
image_patch_size = 512
network_input_size = SRF_OUTPUT_SIZE_LAMBDA[sensor_type](image_patch_size) # 输出(size,size,3)或(size,size,1)
reconstruction_network_type = "res_block_u_net"
dataset_name = "CAVE1024-MAT"
loss_type = 'mae'
checkpoints_path = './checkpoints/' + tag + '/' + task_discription + '/' + time2file_name(str(datetime.datetime.now()))
# print(checkpoints_path)
if not os.path.exists(checkpoints_path):
    os.makedirs(checkpoints_path)
logger = gen_log(checkpoints_path)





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
    "doe_sperate_num":doe_sperate_num, 
    "doe_initializer": height_map_initializer, # DOE初始化
    "sensor_type": sensor_type,                   # 传感器类型，如rgb等
    "sensor_responce_curve": sensor_responce_curve,
    "sensor_scale": sensor_scale,
    "noise_sigma": noise_sigma,
    "reconstruction_network_type": reconstruction_network_type,
    "doe_height_map_noise": doe_height_map_noise,
    "should_use_planar_incidence":should_use_planar_incidence,
    "skip_optical_encoding":skip_optical_encoding,
    "height_base_learnable": height_base_learnable
}

# if controlled_model_args is not None:
#     with open(checkpoints_path + "/controlled_model_args.json", 'a+') as model_args_json:
#         json.dump(controlled_model_args, model_args_json)






# controlled_model_args_save_path = checkpoints_path + '/doe_params.json'
# with open(controlled_model_args_save_path, 'w') as f:
#     json.dump(controlled_model_args, f)

# device_ids = [0,1]
device_ids = [0]
model = DOE_imaging_system(**controlled_model_args).cuda()
model = nn.DataParallel(model, device_ids = device_ids)
# optimizer = torch.optim.Adam(model.parameters(), lr = learning_rate_of_network, betas=(0.9, 0.999))
# 可以在网络层后面添加{'params': weight_p, 'weight_decay':1e-5},给单独的network层增加regular
# 也可以加在最后面实现整体的l2 regular
# optimizer = torch.optim.Adam([{'params': model.module.optical_system.parameters()}, 
#                               {'params': model.module.reconstruction_network.parameters(), 'lr': learning_rate_of_network, 'weight_decay':1e-4}], 
#                               lr = learning_rate_of_imaging_system, betas=(0.9, 0.999))
optimizer = torch.optim.Adam([{'params': model.module.optical_system.parameters()}, 
                              {'params': model.module.reconstruction_network.parameters(), 'lr': learning_rate_of_network}], 
                              lr = learning_rate_of_imaging_system, betas=(0.9, 0.999))
# layer.kernel_regularizer = tf.keras.regularizers.l2(l2=0.0001)
assert loss_type is not None, 'No loss function'
if loss_type == 'mae':
    loss_function = nn.L1Loss().cuda()
elif loss_type == 'mse':
    loss_function = nn.MSELoss().cuda()
else:
    assert 1 == 0,'Wrong loss function!'

alpha = 0.0001 # residual similarity loss 0.0001？
beta = 0.0001 # fisher information loss

model_args = {
    "image_patch_size": image_patch_size,   # 图片尺寸
    "sensor_distance": sensor_distance,     # DOE距离传感器距离
    "doe_material": doe_material,
    "doe_level": doe_level,
    "doe_sperate_num":doe_sperate_num,
    "doe_pixel_size": doe_pixel_size,       # 单个单元尺寸    
    "doe_resolution": doe_resolution,    # DOE的单元分辨率
    "input_wave_list_type": input_wave_list_type,
    "input_wave_number": input_wave_number,                # 光谱分辨率
    "scene_depth_list": scene_depth_list,             # 场景深度
    "doe_layer_type": doe_layer_type,       # DOE层的类型？
    "doe_initializer": height_map_initializer, # DOE初始化
    "sensor_type": sensor_type,                   # 传感器类型，如rgb等
    "sensor_scale":sensor_scale,
    "sensor_responce_curve_type": sensor_responce_curve_type,
    "noise_sigma": noise_sigma,
    "reconstruction_network_type": reconstruction_network_type,
    "doe_height_map_noise": doe_height_map_noise,
    "should_use_planar_incidence":should_use_planar_incidence,
    "skip_optical_encoding": skip_optical_encoding,
    "loss_type" : loss_type,
    "alpha" : alpha,
    "beta" : beta,
    "total_epoch": epoch,
    "batch_size": batch_size,
    "epoch_sam_num": epoch_sam_num,
    "learning_rate_of_imaging_system": learning_rate_of_imaging_system,
    "learning_rate_of_network": learning_rate_of_network,
    "learning_rate_decay_rate": learning_rate_decay_rate,
    "learning_rate_decay_period_epoch": learning_rate_decay_period_epoch,
    "height_base_learnable":  height_base_learnable
}
controlled_model_args_save_path = checkpoints_path + '/doe_params.json'
with open(controlled_model_args_save_path, 'w') as f:
    json.dump(model_args, f)


training_dataset = Load_Training_dataset("/data1/DOE_Traindata/CAVE_mat/train/")
testing_dataset = Load_Testing_dataset("/data1/DOE_Traindata/CAVE_mat/test_512patch/")
# assert 1 == 0,'stop'
# training_dataset = load_512_hyper_dataset("/data1/DOE_Traindata/CAVE_mat/dataloader_test/")



def test(epoch, logger):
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
            _, _, model_out = model(gt_batch) #bs,1,27,512,512
        end = time.time()
        pred[i * test_batch_size: (i + 1) * test_batch_size,:,:,:] = model_out.cpu().numpy()

        for k in range(test_batch_size):
            psnr_total += torch_psnr(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
            ssim_total += torch_ssim(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
        
        
        test_time += (end - begin)
    psnr_total = psnr_total / (batch_sam_num * test_batch_size)
    ssim_total = ssim_total / (batch_sam_num * test_batch_size)
    pred = pred.transpose((0, 2, 3, 1))
    gt = gt.transpose((0, 2, 3, 1))

    logger.info('===> Epoch {}: testing psnr = {:.2f}, ssim = {:.3f}, time: {:.2f}'.format((epoch + 1), psnr_total, ssim_total, test_time))
    model.train()
    return pred, gt, psnr_total, ssim_total

def main(learning_rate_of_imaging_system, learning_rate_of_network, learning_rate_decay_rate):
    # checkpoints_path
    result_path = checkpoints_path + '/recon'
    model_path = checkpoints_path + '/model_parameter'
    if not os.path.exists(result_path):
        os.makedirs(result_path)
    if not os.path.exists(model_path):
        os.makedirs(model_path)
    
    # logger = gen_log(model_path)
    logger.info("Learning rate: (optical system: {}), (network: {}), batch_size:{}.\n".format(learning_rate_of_imaging_system, learning_rate_of_network, batch_size))
    psnr_max = 0
    # model
    for i in range(epoch):
        epoch_loss = 0
        epoch_RS_loss = 0
        epoch_fisher_loss = 0
        epoch_sensor_max = 0
        begin = time.time()
        # 学习率衰减, learning_rate_decay_period_epoch回合下降至原值的0.9
        if ((i + 1) % learning_rate_decay_period_epoch == 0) and (i != 0):
            learning_rate_of_imaging_system = learning_rate_of_imaging_system * learning_rate_decay_rate
            learning_rate_of_network = learning_rate_of_network * learning_rate_decay_rate
            optimizer.param_groups[0]['lr'] = learning_rate_of_imaging_system
            optimizer.param_groups[1]['lr'] = learning_rate_of_network
            logger.info("Change Learning rate to: (optical system: {:.6f}), (network: {:.6f}).\n".format(learning_rate_of_imaging_system, learning_rate_of_network))
            # print('change learning rate')
        
        for j in range(step_per_epoch):
            GT_data_batch = crop_512_patches_from_dataset(dataset = training_dataset, batch_size = batch_size).cuda()       
            optimizer.zero_grad() 
            # imaging_system_optimizer.zero_grad()
            # reconstruct_network_optimizer.zero_grad()
            # 可以看一下已经训练好的模型是否表现为psf不相关
            sensor_max, psfs, output = model(GT_data_batch)
            epoch_sensor_max += sensor_max.data
            # print(psfs[0].size())
            rgb_psfs = psf_to_rgb(psf = psfs[0], sensor_responce_curve = sensor_responce_curve)
            
            Loss = loss_function(output,GT_data_batch)
            RS_loss = residual_similarity_loss(psf = rgb_psfs, altha = 20, spetral_correlation_weight = True)
            fisher_loss = fisher_information_loss(psf = rgb_psfs, dx = 10*1e-9, std = 0.0001)
            Losses = Loss + RS_loss * alpha + fisher_loss * beta

            epoch_loss += Losses.data
            epoch_RS_loss += RS_loss.data 
            epoch_fisher_loss += fisher_loss.data
            Losses.backward()
            # for name, param in model.module.optical_system.named_parameters():
                # print(name, param.grad)
            # imaging_system_optimizer.step()
            # reconstruct_network_optimizer.step()
            optimizer.step()
        end = time.time()
        # if set_psf_loss:
        #     logger.info("===> Epoch {} Complete: Avg.Loss: {:.6f} Psf.Loss: {:.6f} time: {:.2f}".format((i+1), epoch_loss/step_per_epoch, epoch_psf_loss/step_per_epoch, (end - begin)))
        # else:
        logger.info("===> Epoch {} Complete: Avg.Loss: {:.6f} Psf.Loss(a={:.4f}): {:.6f} Fisher.Loss(b={:.4f}): {:.6f} Sensor max: {:.4f} time: {:.2f}".format((i+1), epoch_loss/step_per_epoch, alpha, epoch_RS_loss/step_per_epoch, beta, epoch_fisher_loss/step_per_epoch, epoch_sensor_max/step_per_epoch,(end - begin)))
            # logger.info("===> Epoch {} Complete: Avg.Loss: {:.6f} time: {:.2f}".format((i+1), epoch_loss/step_per_epoch, (end - begin)))

        pred, gt, psnr_total, ssim_total = test(i, logger)
        
        # (pred, truth, psnr_all, ssim_all, psnr_mean, ssim_mean) = test(epoch, logger)

        if psnr_total > psnr_max:
            psnr_max = psnr_total
            if psnr_max > 27:
                parameter_save_path = model_path + '/' + "/model_epoch_{}.pth".format((i+1))
                torch.save(model.state_dict(), parameter_save_path)
                pred_save_path = result_path + '/' + 'Test_epoch{}_psnr{:.2f}_ssim{:.3f}'.format((i+1), psnr_max, ssim_total) + '.mat'
                scipy.io.savemat(pred_save_path, {'truth':gt, 'pred': pred, 'psnr':psnr_max, 'ssim':ssim_total})

        #     if psnr_mean > 27 :
        #         name = result_path + '/' + 'Test_{}_{:.2f}_{:.3f}'.format(epoch, psnr_max, ssim_mean) + '.mat'
        #         scio.savemat(name, {'truth':truth, 'pred': pred, 'psnr_list':psnr_all, 'ssim_list':ssim_all})
        #         checkpoint(epoch, model_path, logger)
    print('Train finish')
        




if __name__ == "__main__":
    main(learning_rate_of_imaging_system, learning_rate_of_network, learning_rate_decay_rate)
     
    # gt_temp = training_dataset[1]
    # processed_data = np.zeros((4, 31, 512, 512), dtype=np.float32)
    # processed_data[0,:,:,:] = gt_temp[:,0:512, 0:512]
    # processed_data[1,:,:,:] = gt_temp[:,0:512, 0+512:512+512]
    # processed_data[2,:,:,:] = gt_temp[:,0+512:512+512, 0:512]
    # processed_data[3,:,:,:] = gt_temp[:,0+512:512+512, 0+512:512+512]
    # processed_data = torch.from_numpy(processed_data)
    # output = model(processed_data)
    # processed_data = processed_data.cpu().numpy().transpose(0,2,3,1)
    # output = output.detach().cpu().numpy().transpose(0,2,3,1)
    # scipy.io.savemat('./cave_dataset_modulate_001.mat', {'gt':processed_data, 'output':output})

    

