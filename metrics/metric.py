import torch 
import torch.nn.functional as F
from metrics.ssim_torch import ssim


def torch_psnr(img, ref):      
    nC = img.shape[0]
    pixel_max = torch.max(ref)
    psnr = 0
    for i in range(nC):
        mse = torch.mean((img[i,:,:] - ref[i,:,:]) ** 2)
        psnr += 20 * torch.log10(pixel_max / torch.sqrt(mse))
    return psnr/nC

# def torch_ssim(img, ref):   
#     assert img.shape[0] == ref.shape[0],'Wrong input shape'
#     ssim_total = 0
#     for i in range(ref.shape[0]):
#         temp = ssim(torch.unsqueeze(img[i,:,:,:],0), torch.unsqueeze(ref[i,:,:,:],0))
#         ssim_total = ssim_total + temp
#     ssim_mea = ssim_total / (ref.shape[0])
#     return ssim_mea

def torch_ssim(img, ref):   
    # temp = ssim(img, ref)
    return ssim(torch.unsqueeze(img,0), torch.unsqueeze(ref,0))
    # return temp


