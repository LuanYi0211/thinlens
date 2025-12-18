from torch.utils.data import Dataset
import os
import scipy
import h5py
import numpy as np
import cv2
import torch
from torchvision import transforms
import random




def crop_512_patches_from_dataset(dataset, batch_size):
    index = np.random.choice(range(len(dataset)), batch_size)
    processed_data = np.zeros((batch_size, 31, 512, 512), dtype=np.float32)
    resize_dateset_in_first_sample = np.random.randint(0, 10)

    for i in range(batch_size):
        _, h, w = dataset[index[i]].shape
        # print(h, w)
        if resize_dateset_in_first_sample == 0 and i == 0:
            # bilinear_interpolation = transforms.Resize(size = [512, 512], interpolation = transforms.InterpolationMode.BILINEAR)
            # print('resize 1')
            temp = np.squeeze(dataset[index[i]])
            temp = temp.transpose((1, 2, 0))
            temp = cv2.resize(temp, (512, 512), interpolation=cv2.INTER_LINEAR)
            temp = temp.transpose((2, 0, 1))
            processed_data[i, :, :, :] = temp
        else:
           x_index = np.random.randint(0, h - 512)
           y_index = np.random.randint(0, w - 512)
            
           gt_img = dataset[index[i]][ :, x_index:x_index + 512, y_index:y_index + 512] 
           gt_img = gt_img.transpose((1, 2, 0))
           rot_angle = random.randint(1,4)
           gt_img = np.rot90(gt_img, rot_angle)
           gt_img = gt_img.transpose((2, 0, 1))
           processed_data[i, :, :, :] = gt_img
    gt_batch = torch.from_numpy(processed_data)
    # gt_batch = torch.unsqueeze(gt_batch, 1)
    return gt_batch
    


#  加载数据集,这个函数将所有数据集都切割加载到内存上，有可能导致内存占满
class load_512_hyper_dataset_and_crop(Dataset):
  def __init__(self, base_dir):
    super(load_512_hyper_dataset_and_crop, self).__init__()
    
    self.data = []  # store all data here
    # go over all files in base_dir
    calcul_num = 0
    dataset_list = os.listdir(base_dir)
    dataset_list.sort()
    # print(len(dataset_list))
    for file in dataset_list:
      if file.endswith('.mat'):
        mat = h5py.File(os.path.join(base_dir, file))["rad"]
        mat = np.array(mat)
        mat = mat / 65535.0 # 31 1024 1024
        # print(mat.shape)
        temp_mat = mat.transpose((1, 2, 0)) # 1024 1024 31
        temp_mat = cv2.resize(temp_mat, (512, 512), interpolation=cv2.INTER_LINEAR) # 512 512 31
        temp_mat = temp_mat.transpose((2, 0, 1))
        self.data.append(temp_mat)

        for i  in range(5):
            x_index = np.random.randint(0, 512)
            y_index = np.random.randint(0, 512)
            temp_mat = mat[:, x_index: x_index + 512, y_index: y_index + 512 ]
            # print(temp_mat.shape)
            self.data.append(temp_mat)


        # mat = scipy.io.loadmat(os.path.join(base_dir, file))
        # mat = (mat['rad']) / 65535
        # self.data.append(mat)
        calcul_num = calcul_num + 1
        print('Loading data: ', file, '| current / total : ', calcul_num, ' / ',len(dataset_list))

  def __len__(self):
    return len(self.data)

  def __getitem__(self,index):
    spad = self.data[index]
    return spad
  



  #  加载数据集,这个函数将所有数据集都切割加载到内存上，有可能导致内存占满
class load_512_hyper_dataset(Dataset):
  def __init__(self, base_dir):
    super(load_512_hyper_dataset, self).__init__()
    
    self.data = []  # store all data here
    # go over all files in base_dir
    calcul_num = 0
    dataset_list = os.listdir(base_dir)
    dataset_list.sort()
    # print(len(dataset_list))
    for file in dataset_list:
      if file.endswith('.mat'):
        mat = h5py.File(os.path.join(base_dir, file))["rad"]
        mat = np.array(mat)
        mat = mat / 65535.0 # 31 1024 1024
        # print(mat.shape)
        # mat = scipy.io.loadmat(os.path.join(base_dir, file))
        # mat = (mat['rad']) / 65535
        self.data.append(mat)
        calcul_num = calcul_num + 1
        print('Loading data: ', file, '| current / total : ', calcul_num, ' / ',len(dataset_list))

  def __len__(self):
    return len(self.data)

  def __getitem__(self,index):
    spad = self.data[index]
    return spad
  



def Load_Training_dataset(path):
    imgs = []
    scene_list = os.listdir(path)
    scene_list.sort()
    print('Training sences:', len(scene_list))
    calcul_num = 0
    for i in range(len(scene_list)):                          #10
        scene_path = path + scene_list[i]
        if 'mat' not in scene_path:
            continue
        img_dict = h5py.File(scene_path)["rad"]
        # img_dict = scipy.io.loadmat(scene_path)
        # scipy.io.savemat
        # if "rad" in img_dict:
        # img = img_dict['rad']
        img = np.array(img_dict)
        img = img / 65535.0
        img = img.astype(np.float32)
        imgs.append(img)
        calcul_num = calcul_num + 1
        print('Train dataset: ', scene_list[i], ' is loaded| current / total : ', calcul_num, ' / ',len(scene_list))
        # print('Sence {} is loaded. {}'.format(i, scene_list[i]))

    return imgs




def Load_Testing_dataset(path):
    imgs = []
    scene_list = os.listdir(path)
    scene_list.sort()
    print('Testing sences:', len(scene_list))
    calcul_num = 0
    for i in range(len(scene_list)):                          #10
        scene_path = path + scene_list[i]
        if 'mat' not in scene_path:
            continue
        data = scipy.io.loadmat(scene_path)
        data = data['rad']
        # img_dict = h5py.File(scene_path)["rad"]
        # img_dict = scipy.io.loadmat(scene_path)
        # scipy.io.savemat
        # if "rad" in img_dict:
        # img = img_dict['rad']
        # img = np.array(img_dict)
        img = data / 65535.0
        img = img.astype(np.float32)
        imgs.append(img)
        calcul_num = calcul_num + 1
        print('Testing Dataset: ', scene_list[i], ' is loaded| current / total : ', calcul_num, ' / ',len(scene_list))
        # print('Sence {} is loaded. {}'.format(i, scene_list[i]))
    return imgs