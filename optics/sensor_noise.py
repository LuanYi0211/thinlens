import torch
import torch.nn as nn

def gaussian_noise(image, std_dev=0.0001):
    noise = torch.normal(mean = 0., std = std_dev, size = image.size()).cuda()
    return image + noise
    # return image + tf.random.normal(tf.shape(image), 0.0, std_dev, dtype=image.dtype)
    # torch.normal(mean=0,std=0.001,size = (2,3))