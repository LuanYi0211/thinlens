import torch
import logging

def time2file_name(time):
    year = time[0:4]
    month = time[5:7]
    day = time[8:10]
    hour = time[11:13]
    minute = time[14:16]
    second = time[17:19]
    time_filename = year + '_' + month + '_' + day + '_' + hour + '_' + minute + '_' + second
    return time_filename

def checkpoint(model, epoch, model_path, logger):
    model_out_path = model_path + "/model_epoch_{}.pth".format(epoch)
    torch.save(model.state_dict(), './checkpoints/test.pth')
    logger.info("Checkpoint saved to {}".format(model_out_path))


def gen_log(model_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO) 
    formatter = logging.Formatter("%(asctime)s - %(levelname)s: %(message)s")
    
    log_file = model_path + '/log.txt'
    fh = logging.FileHandler(log_file, mode='a')
    fh.setLevel(logging.INFO) 
    fh.setFormatter(formatter)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    return logger

def tikhonov_inverse_fast(Y, G, v=None, beta=0, gamma=1e-1, dataformats='SDHW'):
    """
    Compute Tikhonov-regularized inverse. This function solves
        argmin_x || y - sum_{k} G_k x_k ||^2 + beta sum_{k} || S x_k ||^2 + gamma || x - v ||^2
    x_k: k-th 2D slice of a 3D volume x
    S: 2D Laplacian operator

    gamma || x ||^2 seems to be required for numerical stability.

    original signal size is assumed to be even.

    Even though the element in the block-diagonal matrix in Woodbuery formula is described as a row vector in our
    equation, the implementation uses a vector for convenience. Be careful about its conjugate transpose.
    """
    if dataformats == 'WlHW':
        Y = Y[None, None, None, ...]  # add batch, color and shot dimension
        G = G[None, None, None, ...]  # add batch, color and shot dimension
        if v is not None:
            v = v[None, None, None, ...]
    elif dataformats == 'SWlHW':
        Y = Y[None, None, ...]  # add batch and color dimension
        G = G[None, None, ...]  # add batch and color dimension
        if v is not None:
            v = v[None, None, ...]
    elif dataformats == 'CSWlHW':
        Y = Y[None, ...]  # add batch dimension
        G = G[None, ...]  # add batch dimension
        if v is not None:
            v = v[None, ...]
    elif dataformats == 'BCWlHW':
        Y = Y.unsqueeze(2)  # add shot dimension
        G = G.unsqueeze(2)
        if v is not None:
            v = v.unsqueeze(2)
    elif dataformats == 'BCSWlHW':
        pass
    else:
        raise NotImplementedError(f'This data format is not supported! [dataformats: {dataformats}]')

    device = Y.device
    dtype = Y.dtype
    _, num_colors, num_shots, wavelength, height, width = G.shape
    batch_sz = Y.shape[0]

    Y_reshape = Y.reshape([batch_sz, num_colors, num_shots, 1, -1]).transpose(2, 4)  # b,c,hw,1,ns
    G_reshape = G.reshape([1, num_colors, num_shots, wavelength, -1]).transpose(2, 4)  # 1,c,hw,wavelength,ns


    GcY = (torch.conj(G_reshape) * Y_reshape).sum(dim=-1, keepdims=True)

    # This part is still not covered in test!
    if v is not None:
        V = gamma * torch.fft.rfft2(v, dim=(-2, -1))
        V_reshape = V.reshape([batch_sz, num_colors, 1, wavelength, -1]).transpose(2, 4)
        GcY += V_reshape

    if not isinstance(gamma, torch.Tensor):
        reg = torch.tensor(gamma, device=device, dtype=dtype)
    else:
        reg = gamma



    # innerprod's imaginary part should be zero.
    # The conjugate transpose is implicitly reflected in the sign of complex multiplication.
    if num_shots == 1:
        PtP = torch.matmul(G_reshape.mT, G_reshape)
        PPh = torch.matmul(G_reshape, G_reshape.mH)
        invM = 1. / reg * (
                torch.eye(wavelength, device=device, dtype=dtype) - PtP / (reg + PPh))

    else:
        pass

    X = torch.matmul(invM, GcY)

    X = X.transpose(2, 3).reshape(batch_sz, num_colors, wavelength, height, width)

    if dataformats == 'SWlHW':
        X = X.reshape(wavelength, height, width)
    elif dataformats == 'CSWlHW':
        X = X.reshape(num_colors, wavelength, height, width)
    elif dataformats == 'BCSWlHW' or dataformats == 'BCWlHW':
        X = X.reshape(batch_sz, num_colors, wavelength, height, width)

    return X


def apply_tikhonov_inverse(captimg, psf, reg_tikhonov):
    """

    Args:
        captimg: (B x C x H x W)
        psf: PSF lateral size should be equal to captimg. (1 x C x Wl x H x W)
        reg_tikhonov: float

    Returns:
        B x C x Wl x H x W

    """

    Fpsf = torch.fft.rfft2(psf, dim=(-2, -1))
    Fcaptimgs = torch.fft.rfft2(captimg, dim=(-2, -1))
    Fpsf = Fpsf.unsqueeze(2)  # add shot dim
    Fcaptimgs = Fcaptimgs.unsqueeze(2)  # add shot dim
    est_X = tikhonov_inverse_fast(Fcaptimgs, Fpsf, v=None, beta=0, gamma=reg_tikhonov,
                                  dataformats='BCSWlHW')
    est_volumes = torch.fft.irfft2(est_X,dim=(-2, -1))#no
    return est_volumes


def wiener_deconvolution(rgb_image, psf, noise_power=1e-4):
    # rgb_image: [batch, 3, H, W]
    # psf: [1, 3, num_spectral_channels, H, W] (假设对每个光谱通道有一个PSF)
    b, num_channels, num_spectral_channels, H, W = psf.shape
    rgb_image_reshape = rgb_image.unsqueeze(2)
    # 执行FFT
    rgb_fft = torch.fft.fft2(rgb_image_reshape, dim=(-2, -1))
    psf_fft = torch.fft.fft2(psf, dim=(-2, -1))

    # 计算维纳滤波器
    psf_conj = torch.conj(psf_fft)
    psf_power = torch.abs(psf_fft) ** 2
    wiener_filter = psf_conj / (psf_power + noise_power)

    # 应用维纳滤波器
    spectral_fft = rgb_fft * wiener_filter
    spectral_init = torch.fft.ifft2(spectral_fft, dim=(-2, -1))
    spectral_abs = torch.abs(spectral_init).reshape(b, num_channels*num_spectral_channels,H,W)
    return spectral_abs
