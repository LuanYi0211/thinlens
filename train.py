import os
os.environ['CUDA_VISIBLE_DEVICES'] = '2'
import json
import datetime
import time
import torch
torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from model import DOE_imaging_system
from dataloader.dataLoaderByTorch import PatchDataset
from metrics.metric import torch_psnr, torch_ssim
from psf_loss import residual_similarity_loss, fisher_information_loss, psf_to_rgb
from constants_parameter import wave_length_list_400_700nm, MATERIAL_REFRACTIVE_INDEX_FUNCS, \
    BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
from utils import time2file_name, gen_log
from tqdm import tqdm

# CUDA and cuDNN settings
torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True

# Input arguments
input_wave_list_type = "400_700_10"
input_wave_list = wave_length_list_400_700nm if input_wave_list_type == "400_700_10" else []
input_wave_number = len(input_wave_list)

# DOE arguments
doe_args = {
    "up_sample_rate": 1,
    "doe_level": 16,
    # "doe_level": 4,
    "doe_resolution": (1024, 1024),
    "doe_pixel_size": 6e-6, # The physical size of each "pixel" on the DOE (6 microns)
    "doe_layer_type": "Sym-lens-doe",   # Symmetrical design
    "lens_focal_length":50*1e-3,
    # "doe_layer_type": "Sperate-doe",
    "doe_material": 'SK1300',
    "doe_refractive_index_func": MATERIAL_REFRACTIVE_INDEX_FUNCS['SK1300'],
    "doe_height_map_noise": 0,
    # "height_map_initializer": './height_map_initializer/height_map_6um_level4.mat',
    "height_map_initializer": None,
    "height_base_learnable": False,
    "quantization_height_base_phase": 2.0 * np.pi
}

# Sensor arguments
sensor_args = {
    "sensor_type": "rgb",
    "sensor_distance": 52.631*1e-3,
    # "sensor_distance": 40*1e-3,
    "sensor_scale": 1,
    "sensor_pixel_size": 2.74*1e-6, # The physical size of each pixel on the sensor (2.74 microns)
    "sensor_responce_curve": BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM,
    "noise_sigma": 0.001
}

# Training arguments
train_args = {
    "tag": doe_args["doe_layer_type"],
    "task_discription": 'DoeThinlens',
    "epoch": 1000,
    "batch_size": 4,
    "learning_rate_of_imaging_system": 0.001,
    "learning_rate_decay_rate_of_imaging_system": 0.8,
    "learning_rate_of_network": 0.0001,
    "learning_rate_decay_rate_of_network": 0.8,
    "learning_rate_decay_period_epoch_of_imaging_system": 1000,
    "learning_rate_decay_period_epoch_of_network": 1000,
    "epoch_sam_num": 3600,
    "image_patch_size": 512,
    "test_image_size": 512,
    # "reconstruction_network_type": "MST_adap",
    # "reconstruction_network_type": "MSTSS",
    # "reconstruction_network_type": "MST++",
    "reconstruction_network_type": "res_block_u_net",
    "loss_type": 'mae',
    "alpha": 0,
    "beta": 0,
    "checkpoints": None,
    # "checkpoints":"/aicp/env/ll/code/thinlens_doe/checkpoints/Sym-lens-doe/726exp_cali_illumi/model_epoch_490.pth",
    # "Fixed_DOE": True
    "Fixed_DOE": False
}

# Create directories
checkpoints_path = f"./checkpoints/{train_args['tag']}/{train_args['task_discription']}{time2file_name(str(datetime.datetime.now()))}"
os.makedirs(checkpoints_path, exist_ok=True)
logger = gen_log(checkpoints_path)

# Model arguments
controlled_model_args = {
    **doe_args,
    **sensor_args,
    "image_patch_size": train_args['image_patch_size'],
    "input_wave_list": input_wave_list,
    "input_wave_number": input_wave_number,
    "scene_depth_list": [1],
    "reconstruction_network_type": train_args['reconstruction_network_type'],
    "should_use_planar_incidence": False,
    "skip_optical_encoding": False # TRUE for restruction network only
}

# Save model arguments
controlled_model_args_save_path = checkpoints_path + '/doe_params.json'
with open(controlled_model_args_save_path, 'w') as f:
    json.dump({k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in controlled_model_args.items() if
               not callable(v)}, f)

# Load datasets
# training_dataset = Load_Training_dataset("/data1/ll/train/")
# testing_dataset = Load_Testing_dataset("/data1/ll/test/")
training_dataset_path = "/aicp/env/ll/datasets/CAVE_np/train/"
testing_dataset_path = "/aicp/env/ll/datasets/CAVE_np/test/"

# Initialize model
device_ids = [0]
model = DOE_imaging_system(**controlled_model_args).cuda()
model = nn.DataParallel(model, device_ids=device_ids)


if train_args["Fixed_DOE"]:
    for param in model.module.optical_system.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam([
        {'params': model.module.reconstruction_network.parameters(), 'lr': train_args['learning_rate_of_network']*0.1}
    ], lr=train_args['learning_rate_of_imaging_system'], betas=(0.9, 0.999))
else:
    optimizer = torch.optim.Adam([
        {'params': model.module.optical_system.parameters(), 'lr': train_args['learning_rate_of_imaging_system']},
        {'params': model.module.reconstruction_network.parameters(), 'lr': train_args['learning_rate_of_network']}
    ], lr=train_args['learning_rate_of_imaging_system'], betas=(0.9, 0.999))
if train_args["checkpoints"] is not None:
    model.load_state_dict(torch.load(train_args["checkpoints"]))

# Loss function
loss_function = nn.L1Loss().cuda() if train_args['loss_type'] == 'mae' else nn.MSELoss().cuda()


# Training function
def test(epoch, logger):
    model.eval()
    psnr_total, ssim_total, test_time = 0, 0, 0
    test_batch_size = 4
    testing_dataset = PatchDataset(testing_dataset_path, patch_size=train_args['test_image_size'], training=False)
    dataloader = DataLoader(testing_dataset, batch_size=test_batch_size, shuffle=False)
    batch_sam_num = len(dataloader)

    for i, data in enumerate(dataloader):
        gt_batch = data.cuda()
        begin = time.time()
        with torch.no_grad():
            model_out, meas, psfs = model(gt_batch)
        end = time.time()
        for k in range(test_batch_size):
            psnr_total += torch_psnr(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
            ssim_total += torch_ssim(model_out[k,:,:,:], gt_batch[k,:,:,:]).detach().cpu().numpy()
        test_time += (end - begin)

    psnr_avg, ssim_avg = psnr_total / (batch_sam_num * test_batch_size), ssim_total / (batch_sam_num * test_batch_size)

    logger.info(f'===> Epoch {epoch + 1}: testing psnr = {psnr_avg:.2f}, ssim = {ssim_avg:.3f}, time: {test_time:.2f}')
    model.train()
    return psnr_avg, ssim_avg

def print_gradients(model):
    """打印模型每一层的平均梯度值。"""
    logger.info("Layer-wise Average Gradients:")
    for name, param in model.named_parameters():
        if param.grad is not None:
            avg_grad = param.grad.abs().mean().item()  # 计算平均梯度
            logger.info(f"{name}: {avg_grad:.6f}")
        else:
            logger.info(f"{name}: No gradient")
def main():
    psnr_max = 0
    training_dataset = PatchDataset(training_dataset_path, patch_size=train_args['image_patch_size'])
    train_loader = DataLoader(training_dataset, batch_size=train_args['batch_size'], shuffle=True)


    for i in range(train_args['epoch']):
        epoch_loss, epoch_RS_loss, epoch_fisher_loss, epoch_sensor_max = 0, 0, 0, 0
        begin = time.time()

        # Learning rate decay
        if (i + 1) % train_args['learning_rate_decay_period_epoch_of_imaging_system'] == 0:
            train_args['learning_rate_of_imaging_system'] *= train_args['learning_rate_decay_rate_of_imaging_system']
            optimizer.param_groups[0]['lr'] = train_args['learning_rate_of_imaging_system']
            logger.info(
                f"Change Learning rate to: (optical system: {train_args['learning_rate_of_imaging_system']:.6f})")
        if (i + 1) % train_args['learning_rate_decay_period_epoch_of_network'] == 0:
            train_args['learning_rate_of_network'] *= train_args['learning_rate_decay_rate_of_network']
            optimizer.param_groups[1]['lr'] = train_args['learning_rate_of_network']
            logger.info(f"Change Learning rate to: (network: {train_args['learning_rate_of_network']:.6f})")

        for j, data in enumerate(tqdm(train_loader)):
            GT_data_batch = data.cuda()
            optimizer.zero_grad()
            output, meas, psfs = model(GT_data_batch)
            # epoch_sensor_max += sensor_max.data
            # rgb_psfs = psf_to_rgb(psfs[0], sensor_args['sensor_responce_curve'])
            Loss = loss_function(output, GT_data_batch)
            # RS_loss = residual_similarity_loss(rgb_psfs, altha=20, spetral_correlation_weight=True)
            # fisher_loss = fisher_information_loss(rgb_psfs, dx=10 * 1e-9, std=0.0001)
            total_loss = Loss

            epoch_loss += total_loss.data
            total_loss.backward()
            optimizer.step()
            # print_gradients(model)
            # psnr_avg, ssim_avg = test(i, logger)
        end = time.time()
        logger.info(
            f"===> Epoch {i + 1} Complete: Avg.Loss: {epoch_loss / (len(training_dataset) // train_args['batch_size']):.6f} Time: {end - begin:.2f}")

        # Testing
        psnr_avg, ssim_avg = test(i, logger)
        if psnr_avg > psnr_max:
            psnr_max = psnr_avg
            if psnr_max > 15:
                parameter_save_path = f"{checkpoints_path}/model_epoch_{i + 1}.pth"
                torch.save(model.state_dict(), parameter_save_path)


if __name__ == "__main__":
    main()
