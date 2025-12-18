import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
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
from optics.sensor_parameter import numpy_hyper_to_rgb_visiual
from utils import time2file_name, gen_log
from tqdm import tqdm
import scipy
from PIL import Image
real_data_path = './real_data/'
height = 2048 # 3456
width = 2048 # 4672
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

checkpoints_dir = "/aicp/env/ll/code/thinlens_doe/checkpoints/Sym-lens-doe/DoeThinlens2025_05_26_06_45_38/"
checkpoints_number = "466"
json_file_dir = checkpoints_dir + "doe_params.json"
with open(json_file_dir, 'r') as json_file:
    controlled_model_args = json.load(json_file)
# print(controlled_model_args["input_wave_list"])
controlled_model_args["input_wave_list"] = np.array(controlled_model_args["input_wave_list"])
controlled_model_args["doe_refractive_index_func"] = MATERIAL_REFRACTIVE_INDEX_FUNCS['SK1300']
device_ids = [0]


controlled_model_args["skip_optical_encoding"] = True
save_path = './eval/'
if not os.path.exists(save_path):
    os.makedirs(save_path)

logger = gen_log(save_path)
model = DOE_imaging_system(**controlled_model_args).cuda()
model = nn.DataParallel(model, device_ids=device_ids)
model.load_state_dict(torch.load(checkpoints_dir+"model_epoch_"+checkpoints_number+".pth"))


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
        real_data[i,:,:,:] = image[:,:2048,:2048]
    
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
            model_out, _ ,_= model(gt_batch) #bs,1,27,512,512
        end = time.time()
        pred = model_out.cpu().numpy()
        test_time += (end - begin)
        # pred_rgb = numpy_hyper_to_rgb_visiual(pred)
        # pred_rgb = pred_rgb / pred_rgb.max()
        # pred_rgb = np.squeeze(pred_rgb.transpose((0,2,3,1)))
        pred = np.squeeze(pred.transpose((0,2,3,1)))
        wavelengths = np.linspace(400, 700, 31)
        pred_squeezed = np.squeeze(pred)
        for band_idx in range(pred_squeezed.shape[2]):
            # 提取单个波段
            band_data = pred_squeezed[:, :, band_idx]

            # 归一化到0-255范围
            band_min = np.min(band_data)
            band_max = np.max(band_data)
            if band_max - band_min > 1e-6:  # 避免除以0
                normalized_band = ((band_data - band_min) / (band_max - band_min) * 255).astype(np.uint8)
            else:
                normalized_band = np.zeros_like(band_data, dtype=np.uint8)

            # 创建图像并保存
            band_image = Image.fromarray(normalized_band)
            filename = f'band_{wavelengths[band_idx]}nm.png'

            if not os.path.exists(os.path.join(save_path, png_list[i][:-4])):
                os.makedirs(os.path.join(save_path, png_list[i][:-4]))

            band_image.save(os.path.join(save_path, png_list[i][:-4], filename))


            # if not os.path.exists(os.path.join(output_dir, png_list[i][:-4])):
            #     os.makedirs(os.path.join(output_dir, png_list[i][:-4]))


        # if save_pred:
        #     scipy.io.savemat(save_path + png_list[i][:-4] +'.mat', {'pred': pred, 'rgb': pred_rgb})
        #     pred_rgb = pred_rgb[:,:,[2,1,0]] * 255.0
        #     cv2.imwrite(save_path + png_list[i][:-4] +".png", pred_rgb)
        # print(png_list[i][:-4] + ' has been preded')

    model.train()
    logger.info('===> Total {}:  time: {:.2f}'.format(len(png_list), test_time))
    return pred


if __name__ == "__main__":
    save_pred = True

    size = 2048
    pred = real_data_test(logger, save_pred, height, width)
