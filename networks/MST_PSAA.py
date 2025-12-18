import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

# ----------------------------------------------
# 辅助层定义（与 MST++ 保持一致）
# ----------------------------------------------

class PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn = fn
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, *args, **kwargs):
        x = self.norm(x)
        return self.fn(x, *args, **kwargs)

class GELU(nn.Module):
    def forward(self, x):
        return F.gelu(x)

class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False),
            GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult),
            GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )

    def forward(self, x):
        out = self.net(x.permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1)


# ----------------------------------------------
# PSSA: Physically-guided Sparse Spectral-Spatial Attention
# ----------------------------------------------

class PSSA(nn.Module):
    """
    基于PSF稀疏mask的光谱-空间注意力模块
    """
    def __init__(self, dim, dim_head, heads, attn_thresh=0.1):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.attn_thresh = attn_thresh

        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)

        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )
        self.dim = dim

    def generate_sparse_mask(self, psfs, spatial_size):
        """
        根据 PSF（b, λ, h, w） 生成稀疏注意力mask
        思路：计算PSF能量相似性 -> 高于阈值则连接
        """
        if psfs is None:
            return None  # 若无PSF则不使用mask

        b, c, h, w = psfs.shape
        psfs_flat = psfs.view(b, c, -1)  # [b, λ, h*w]
        # 对每个位置计算PSF能量向量
        psf_energy = F.normalize(psfs_flat, dim=1)  # 归一化能量谱
        corr = torch.einsum('bci,bcj->bij', psf_energy, psf_energy)  # [b, hw, hw]
        mask = (corr > self.attn_thresh).float()
        mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)  # 扩展到多头
        return mask


    def forward(self, x_in, psfs=None, window_size=8):
        """
        x_in: [b, h, w, c]
        psfs: [b, λ, h_psf, w_psf]
        """
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)

        q_inp = self.to_q(x)
        k_inp = self.to_k(x)
        v_inp = self.to_v(x)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                      (q_inp, k_inp, v_inp))

        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)

        # 改为局部窗口注意力
        hw = h * w
        attn_out = torch.zeros_like(q)

        # 预计算PSF稀疏mask（可选）
        sparse_mask = self.generate_sparse_mask(psfs, (h, w))

        # 将特征划分为window_size×window_size小块
        win_h, win_w = window_size, window_size
        for i in range(0, h, win_h):
            for j in range(0, w, win_w):
                # 提取当前窗口
                h_start, h_end = i, min(i + win_h, h)
                w_start, w_end = j, min(j + win_w, w)
                idx = torch.arange(h_start * w + w_start, h_end * w + w_end, device=x.device)
                idx = idx.long()

                q_win = q[:, :, idx, :]
                k_win = k[:, :, idx, :]
                v_win = v[:, :, idx, :]

                # 仅局部计算
                attn_win = torch.einsum('b h i d, b h j d -> b h i j', q_win, k_win) * self.rescale

                # 稀疏mask（在局部块内）
                if sparse_mask is not None:
                    local_mask = sparse_mask[:, :, idx][:, :, :, idx]
                    attn_win = attn_win.masked_fill(local_mask == 0, float('-inf'))

                attn_win = F.softmax(attn_win, dim=-1)
                attn_out[:, :, idx, :] = torch.einsum('b h i j, b h j d -> b h i d', attn_win, v_win)

        x = attn_out.reshape(b, h * w, self.num_heads * self.dim_head)
        out_c = self.proj(x).view(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p

# ----------------------------------------------
# MSAB with PSSA
# ----------------------------------------------

class PSSA_Block(nn.Module):
    def __init__(self, dim, dim_head, heads, num_blocks):
        super().__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                PSSA(dim=dim, dim_head=dim_head, heads=heads),
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x, psfs=None):
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x, psfs) + x
            x = ff(x) + x
        return x.permute(0, 3, 1, 2)


# ----------------------------------------------
# MST_PSSA 主体结构
# ----------------------------------------------

class MST_PSSA(nn.Module):
    def __init__(self, in_channels=3, out_channels=31, n_feat=31, stage=3):
        super(MST_PSSA, self).__init__()
        self.stage = stage
        self.conv_in = nn.Conv2d(in_channels, n_feat, 3, 1, 1, bias=False)
        modules_body = [PSSA_Block(dim=31, dim_head=31, heads=1, num_blocks=1) for _ in range(stage)]
        self.body = nn.Sequential(*modules_body)
        self.conv_out = nn.Conv2d(n_feat, out_channels, 3, 1, 1, bias=False)

    def forward(self, x, psfs=None):
        """
        x: [b, c, h, w]
        psfs: [b, λ, h_psf, w_psf]
        """
        b, c, h_inp, w_inp = x.shape
        hb, wb = 8, 8
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')

        x = self.conv_in(x)
        h = x
        for layer in self.body:
            h = layer(h, psfs)
        h = self.conv_out(h)
        h += x

        return h[:, :, :h_inp, :w_inp]
