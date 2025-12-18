import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
import json
import datetime
import time
import torch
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
import scipy

input_wave_list_type = "400_700_10"
input_wave_list = wave_length_list_400_700nm if input_wave_list_type == "400_700_10" else []
input_wave_number = len(input_wave_list)
sensor_responce_curve_type = "BFS_U3_200S7C_BGR"
if sensor_responce_curve_type == "BFS_U3_200S7C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = BFS_U3_200S7C_BGR_31_CHANNEL_400_700NM
elif sensor_responce_curve_type == "TS5MSGV_36M_C_BGR" and input_wave_list_type == "400_700_10":
    from constants_parameter import TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
    sensor_responce_curve = TS5MSGV_36M_C_BGR_31_CHANNEL_400_700NM
else:
    assert 1 == 0, 'Wrong sensor responce curve'

checkpoints_dir = "/aicp/env/ll/code/thinlens_doe/checkpoints/Sym-lens-doe/DoeThinlens2025_10_10_14_34_36/"
checkpoints_number = "159"
json_file_dir = checkpoints_dir + "doe_params.json"
with open(json_file_dir, 'r') as json_file:
    controlled_model_args = json.load(json_file)
# print(controlled_model_args["input_wave_list"])
controlled_model_args["input_wave_list"] = np.array(controlled_model_args["input_wave_list"])
controlled_model_args["doe_refractive_index_func"] = MATERIAL_REFRACTIVE_INDEX_FUNCS['SK1300']
device_ids = [0]
testing_dataset_path = "/aicp/env/ll/datasets/CAVE_np/test/"
testing_dataset = PatchDataset(testing_dataset_path, patch_size=512, training=False)
dataloader = DataLoader(testing_dataset, batch_size=1, shuffle=False)
model = DOE_imaging_system(**controlled_model_args).cuda()
model = nn.DataParallel(model, device_ids=device_ids)
model.load_state_dict(torch.load(checkpoints_dir+"model_epoch_"+checkpoints_number+".pth"))
for i, data in enumerate(dataloader):
    gt_batch = data.cuda()
    begin = time.time()
    with torch.no_grad():
        model.eval()
        # 需要修改model ma 内的输出个数才可以运行
        model_out,x,psfs = model(gt_batch)
    # === 新增保存代码 ===
    # 将数据转到CPU并转为numpy
    model_out_np = model_out.detach().cpu().numpy()  # [b,c,h,w]
    for k in range(1):
        psnr = torch_psnr(model_out[k, :, :, :], gt_batch[k, :, :, :]).detach().cpu().numpy()
        ssim = torch_ssim(model_out[k, :, :, :], gt_batch[k, :, :, :]).detach().cpu().numpy()

        print(psnr)
        print(ssim)
        # scipy.io.savemat('./result/' + str(k) + '_' + 'psnr' + '_' + 'ssim' + '.mat',model_out.squeeze().detach().cpu().numpy())
        # 保存为MAT文件（每个batch单独保存）
        save_path = os.path.join('result',f"{i}_{k}_{psnr:.2f}_{ssim:.2f}.mat")
        scipy.io.savemat(save_path, {'model_out': model_out_np[k, :, :, :],'measurement': x[k, :, :, :].detach().cpu().numpy(),'gt': gt_batch[k, :, :, :].detach().cpu().numpy()})
height_map = model.module.doelayer.preprocess_height_map().detach().cpu().numpy()
psfs = psfs[0].detach().cpu().numpy()
scipy.io.savemat('./doe_info.mat', {'psfs': psfs, 'height_map': height_map})

print(psfs.shape)
