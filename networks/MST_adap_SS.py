# 在MST_Plus_Plus.py文件中添加以下新模块
import torch.nn as nn
import torch
import torch.nn.functional as F
from einops import rearrange
import math
import warnings
from torch.nn.init import _calculate_fan_in_and_fan_out

def _no_grad_trunc_normal_(tensor, mean, std, a, b):
    def norm_cdf(x):
        return (1. + math.erf(x / math.sqrt(2.))) / 2.

    if (mean < a - 2 * std) or (mean > b + 2 * std):
        warnings.warn("mean is more than 2 std from [a, b] in nn.init.trunc_normal_. "
                      "The distribution of values may be incorrect.",
                      stacklevel=2)
    with torch.no_grad():
        l = norm_cdf((a - mean) / std)
        u = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * l - 1, 2 * u - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
    # type: (Tensor, float, float, float, float) -> Tensor
    return _no_grad_trunc_normal_(tensor, mean, std, a, b)


def variance_scaling_(tensor, scale=1.0, mode='fan_in', distribution='normal'):
    fan_in, fan_out = _calculate_fan_in_and_fan_out(tensor)
    if mode == 'fan_in':
        denom = fan_in
    elif mode == 'fan_out':
        denom = fan_out
    elif mode == 'fan_avg':
        denom = (fan_in + fan_out) / 2
    variance = scale / denom
    if distribution == "truncated_normal":
        trunc_normal_(tensor, std=math.sqrt(variance) / .87962566103423978)
    elif distribution == "normal":
        tensor.normal_(std=math.sqrt(variance))
    elif distribution == "uniform":
        bound = math.sqrt(3 * variance)
        tensor.uniform_(-bound, bound)
    else:
        raise ValueError(f"invalid distribution {distribution}")


def lecun_normal_(tensor):
    variance_scaling_(tensor, mode='fan_in', distribution='truncated_normal')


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

def conv(in_channels, out_channels, kernel_size, bias=False, padding = 1, stride = 1):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2), bias=bias, stride=stride)


def shift_back(inputs,step=2):          # input [bs,28,256,310]  output [bs, 28, 256, 256]
    [bs, nC, row, col] = inputs.shape
    down_sample = 256//row
    step = float(step)/float(down_sample*down_sample)
    out_col = row
    for i in range(nC):
        inputs[:,i,:,:out_col] = \
            inputs[:,i,:,int(step*i):int(step*i)+out_col]
    return inputs[:, :, :, :out_col]

class MS_MSA(nn.Module):
    def __init__(
            self,
            dim,
            dim_head,
            heads,
    ):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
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

    def forward(self, x_in):
        """
        x_in: [b,h,w,c]
        return out: [b,h,w,c]
        """
        b, h, w, c = x_in.shape
        x = x_in.reshape(b,h*w,c)
        q_inp = self.to_q(x)
        k_inp = self.to_k(x)
        v_inp = self.to_v(x)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                                (q_inp, k_inp, v_inp))
        v = v
        # q: b,heads,hw,c
        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)
        attn = (k @ q.transpose(-2, -1))   # A = K^T*Q
        attn = attn * self.rescale
        attn = attn.softmax(dim=-1)
        x = attn @ v   # b,heads,d,hw
        x = x.permute(0, 3, 1, 2)    # Transpose
        x = x.reshape(b, h * w, self.num_heads * self.dim_head)
        out_c = self.proj(x).view(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b,h,w,c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        out = out_c + out_p

        return out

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
        """
        x: [b,h,w,c]
        return out: [b,h,w,c]
        """
        out = self.net(x.permute(0, 3, 1, 2))
        return out.permute(0, 2, 3, 1)

class MSAB(nn.Module):
    def __init__(
            self,
            dim,
            dim_head,
            heads,
            num_blocks,
    ):
        super().__init__()
        self.blocks = nn.ModuleList([])
        for _ in range(num_blocks):
            self.blocks.append(nn.ModuleList([
                MS_MSA(dim=dim, dim_head=dim_head, heads=heads),
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out: [b,c,h,w]
        """
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        out = x.permute(0, 3, 1, 2)
        return out

class MST(nn.Module):
    def __init__(self, in_dim=31, out_dim=31, dim=31, stage=2, num_blocks=[2,4,4]):
        super(MST, self).__init__()
        self.dim = dim
        self.stage = stage

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_stage = dim
        for i in range(stage):
            self.encoder_layers.append(nn.ModuleList([
                MSAB(
                    dim=dim_stage, num_blocks=num_blocks[i], dim_head=dim, heads=dim_stage // dim),
                nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False),
            ]))
            dim_stage *= 2

        # Bottleneck
        self.bottleneck = MSAB(
            dim=dim_stage, dim_head=dim, heads=dim_stage // dim, num_blocks=num_blocks[-1])

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_stage, dim_stage // 2, 1, 1, bias=False),
                MSAB(
                    dim=dim_stage // 2, num_blocks=num_blocks[stage - 1 - i], dim_head=dim,
                    heads=(dim_stage // 2) // dim),
            ]))
            dim_stage //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

        #### activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """

        # Embedding
        fea = self.embedding(x)

        # Encoder
        fea_encoder = []
        for (MSAB, FeaDownSample) in self.encoder_layers:
            fea = MSAB(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)

        # Decoder
        for i, (FeaUpSample, Fution, LeWinBlcok) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.stage-1-i]], dim=1))
            fea = LeWinBlcok(fea)

        # Mapping
        out = self.mapping(fea) + x

        return out

class MST_Plus_Plus(nn.Module):
    def __init__(self, in_channels=3, out_channels=31, n_feat=31, stage=3):
        super(MST_Plus_Plus, self).__init__()
        self.stage = stage
        self.conv_in = nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=(3 - 1) // 2,bias=False)
        modules_body = [MST(dim=31, stage=2, num_blocks=[1,1,1]) for _ in range(stage)]
        self.body = nn.Sequential(*modules_body)
        self.conv_out = nn.Conv2d(n_feat, out_channels, kernel_size=3, padding=(3 - 1) // 2,bias=False)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """
        b, c, h_inp, w_inp = x.shape
        hb, wb = 8, 8
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')
        x = self.conv_in(x)
        h = self.body(x)
        h = self.conv_out(h)
        h += x
        return h[:, :, :h_inp, :w_inp]

class SparseMSA(nn.Module):
    """
    稀疏多头自注意力 - 基于局部窗口的稀疏注意力
    """

    def __init__(self, dim, dim_head, heads, window_size=8):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.window_size = window_size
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

    def window_partition(self, x, window_size):
        """
        将特征图划分为非重叠窗口
        x: [b, h, w, c]
        return: [b*num_windows, window_size, window_size, c]
        """
        b, h, w, c = x.shape
        x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
        windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, c)
        return windows

    def window_reverse(self, windows, window_size, h, w):
        """
        将窗口重组回特征图
        windows: [b*num_windows, window_size, window_size, c]
        return: [b, h, w, c]
        """
        b = int(windows.shape[0] / (h * w / window_size / window_size))
        x = windows.view(b, h // window_size, w // window_size, window_size, window_size, -1)
        x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)
        return x

    def forward(self, x_in):
        """
        x_in: [b,h,w,c]
        return out: [b,h,w,c]
        """
        b, h, w, c = x_in.shape

        # 窗口划分
        x_windows = self.window_partition(x_in, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, c)

        # 计算Q, K, V
        q_inp = self.to_q(x_windows)
        k_inp = self.to_k(x_windows)
        v_inp = self.to_v(x_windows)

        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                      (q_inp, k_inp, v_inp))

        # 稀疏注意力计算（仅在窗口内）
        q = q.transpose(-2, -1)
        k = k.transpose(-2, -1)
        v = v.transpose(-2, -1)
        q = F.normalize(q, dim=-1, p=2)
        k = F.normalize(k, dim=-1, p=2)

        attn = (k @ q.transpose(-2, -1))  # A = K^T*Q
        attn = attn * self.rescale
        attn = attn.softmax(dim=-1)

        x = attn @ v  # b,heads,d,window_size^2
        x = x.permute(0, 3, 1, 2)  # Transpose
        x = x.reshape(-1, self.window_size * self.window_size, self.num_heads * self.dim_head)
        out_c = self.proj(x)

        # 窗口重组
        out_c = out_c.view(-1, self.window_size, self.window_size, c)
        out_c = self.window_reverse(out_c, self.window_size, h, w)

        # 位置编码
        out_p = self.pos_emb(v_inp.view(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        out = out_c + out_p

        return out


class SpectralSpatialMSA(nn.Module):
    """
    光谱-空间分离注意力机制
    """

    def __init__(self, dim, dim_head, heads):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head

        # 空间注意力
        self.space_to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.space_to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.space_to_v = nn.Linear(dim, dim_head * heads, bias=False)

        # 光谱注意力
        self.spectral_to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_v = nn.Linear(dim, dim_head * heads, bias=False)

        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads * 2, dim, bias=True)  # *2 因为融合了两个注意力

        self.space_pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
        )

        self.spectral_pos_emb = nn.Sequential(
            nn.Conv1d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
        )

    def forward(self, x_in):
        """
        x_in: [b,h,w,c] - 其中c是光谱维度
        return out: [b,h,w,c]
        """
        b, h, w, c = x_in.shape

        # 空间注意力分支
        x_space = x_in.reshape(b, h * w, c)
        q_space = self.space_to_q(x_space)
        k_space = self.space_to_k(x_space)
        v_space = self.space_to_v(x_space)

        q_s, k_s, v_s = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                            (q_space, k_space, v_space))

        # 空间注意力计算
        q_s = q_s.transpose(-2, -1)
        k_s = k_s.transpose(-2, -1)
        v_s = v_s.transpose(-2, -1)
        q_s = F.normalize(q_s, dim=-1, p=2)
        k_s = F.normalize(k_s, dim=-1, p=2)

        attn_space = (k_s @ q_s.transpose(-2, -1))
        attn_space = attn_space * self.rescale
        attn_space = attn_space.softmax(dim=-1)

        out_space = attn_space @ v_s
        out_space = out_space.permute(0, 3, 1, 2)
        out_space = out_space.reshape(b, h * w, self.num_heads * self.dim_head)

        # 光谱注意力分支
        x_spectral = x_in.permute(0, 2, 1, 3).reshape(b * w, h, c)  # 对每个空间列进行光谱注意力
        q_spectral = self.spectral_to_q(x_spectral)
        k_spectral = self.spectral_to_k(x_spectral)
        v_spectral = self.spectral_to_v(x_spectral)

        q_sp, k_sp, v_sp = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                               (q_spectral, k_spectral, v_spectral))

        # 光谱注意力计算
        q_sp = q_sp.transpose(-2, -1)
        k_sp = k_sp.transpose(-2, -1)
        v_sp = v_sp.transpose(-2, -1)
        q_sp = F.normalize(q_sp, dim=-1, p=2)
        k_sp = F.normalize(k_sp, dim=-1, p=2)

        attn_spectral = (k_sp @ q_sp.transpose(-2, -1))
        attn_spectral = attn_spectral * self.rescale
        attn_spectral = attn_spectral.softmax(dim=-1)

        out_spectral = attn_spectral @ v_sp
        out_spectral = out_spectral.permute(0, 3, 1, 2)
        out_spectral = out_spectral.reshape(b * w, h, self.num_heads * self.dim_head)
        out_spectral = out_spectral.reshape(b, w, h, -1).permute(0, 2, 1, 3).reshape(b, h * w, -1)

        # 融合两个注意力分支
        fused = torch.cat([out_space, out_spectral], dim=-1)
        out = self.proj(fused).view(b, h, w, c)

        # 添加位置编码
        space_pos = self.space_pos_emb(x_in.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        out = out + space_pos

        return out


class EnhancedMSAB(nn.Module):
    """
    增强的多尺度注意力块 - 集成稀疏和光谱-空间注意力
    """

    def __init__(self, dim, dim_head, heads, num_blocks, attention_type='sparse'):
        super().__init__()
        self.blocks = nn.ModuleList([])
        self.attention_type = attention_type

        for i in range(num_blocks):
            if attention_type == 'sparse':
                attention_layer = SparseMSA(dim=dim, dim_head=dim_head, heads=heads)
            elif attention_type == 'spectral_spatial':
                attention_layer = SpectralSpatialMSA(dim=dim, dim_head=dim_head, heads=heads)
            else:  # 原始注意力
                attention_layer = MS_MSA(dim=dim, dim_head=dim_head, heads=heads)

            self.blocks.append(nn.ModuleList([
                attention_layer,
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out: [b,c,h,w]
        """
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        out = x.permute(0, 3, 1, 2)
        return out





class EfficientSpectralSpatialMSA(nn.Module):
    """
    更高效的光谱-空间注意力 - 可选的空间注意力类型
    """

    def __init__(self, dim, dim_head, heads, spatial_attention_type='conv'):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.dim = dim
        self.spatial_attention_type = spatial_attention_type

        # 空间注意力分支
        if spatial_attention_type == 'conv':
            # 轻量卷积空间注意力
            self.spatial_attention = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
                GELU(),
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
            )
        elif spatial_attention_type == 'depthwise':
            # 深度可分离卷积
            self.spatial_attention = nn.Sequential(
                nn.Conv2d(dim, dim, 3, 1, 1, groups=dim),
                GELU(),
                nn.Conv2d(dim, dim, 1, 1, 0),  # 点卷积混合通道信息
            )
        elif spatial_attention_type == 'minimal':
            # 最小化空间注意力 - 单层卷积
            self.spatial_attention = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        else:
            raise ValueError(f"Unsupported spatial attention type: {spatial_attention_type}")

        # 光谱注意力分支（保持完整）
        self.spectral_to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_v = nn.Linear(dim, dim_head * heads, bias=False)

        self.spectral_rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)

        # 可选的融合方式
        self.fusion = nn.Sequential(
            nn.Conv2d(dim * 2, dim, 1, 1, 0),
            GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        )

    def forward(self, x_in):
        b, h, w, c = x_in.shape

        # 空间分支
        spatial_feat = self.spatial_attention(x_in.permute(0, 3, 1, 2))
        spatial_feat = spatial_feat.permute(0, 2, 3, 1)

        # 光谱分支
        x_spectral = x_in.reshape(b, h * w, c)
        q_spectral = self.spectral_to_q(x_spectral)
        k_spectral = self.spectral_to_k(x_spectral)
        v_spectral = self.spectral_to_v(x_spectral)

        q_sp, k_sp, v_sp = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                               (q_spectral, k_spectral, v_spectral))

        # 光谱注意力
        q_sp = q_sp.transpose(-2, -1)
        k_sp = k_sp.transpose(-2, -1)
        v_sp = v_sp.transpose(-2, -1)
        q_sp = F.normalize(q_sp, dim=-1, p=2)
        k_sp = F.normalize(k_sp, dim=-1, p=2)

        attn_spectral = (k_sp @ q_sp.transpose(-2, -1)) * self.spectral_rescale
        attn_spectral = attn_spectral.softmax(dim=-1)

        out_spectral = attn_spectral @ v_sp
        out_spectral = out_spectral.permute(0, 3, 1, 2).reshape(b, h * w, -1)
        spectral_feat = self.proj(out_spectral).view(b, h, w, c)

        # 特征融合
        fused = torch.cat([
            spatial_feat.permute(0, 3, 1, 2),
            spectral_feat.permute(0, 3, 1, 2)
        ], dim=1)

        out = self.fusion(fused).permute(0, 2, 3, 1)
        return out


class SpectralFocusedMSAB(nn.Module):
    """
    光谱专注的多尺度注意力块
    """

    def __init__(self, dim, dim_head, heads, num_blocks,
                 spatial_type='minimal', spectral_heads_ratio=2.0):
        super().__init__()
        self.blocks = nn.ModuleList([])

        # 可以增加光谱注意力的头数
        enhanced_heads = int(heads * spectral_heads_ratio)

        for _ in range(num_blocks):
            attention_layer = EfficientSpectralSpatialMSA(
                dim=dim,
                dim_head=dim_head,
                heads=enhanced_heads,  # 更多的头给光谱注意力
                spatial_attention_type=spatial_type
            )

            self.blocks.append(nn.ModuleList([
                attention_layer,
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        for (attn, ff) in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        out = x.permute(0, 3, 1, 2)
        return out


class SpectralFocusedMST(nn.Module):
    """
    光谱专注的MST网络 - 专门为高光谱重建优化
    """

    def __init__(self, in_dim=31, out_dim=31, dim=31, stage=2, num_blocks=[2, 4, 4],
                 spectral_heads_ratio=2.0, spatial_type = 'conv'):
        super(SpectralFocusedMST, self).__init__()
        self.dim = dim
        self.stage = stage

        # Input projection
        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder
        self.encoder_layers = nn.ModuleList([])
        dim_stage = dim
        for i in range(stage):
            self.encoder_layers.append(nn.ModuleList([
                SpectralFocusedMSAB(
                    dim=dim_stage, num_blocks=num_blocks[i], dim_head=dim,
                    heads=dim_stage // dim, spectral_heads_ratio=spectral_heads_ratio, spatial_type=spatial_type),
                nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False),
            ]))
            dim_stage *= 2

        # Bottleneck
        self.bottleneck = SpectralFocusedMSAB(
            dim=dim_stage, dim_head=dim, heads=dim_stage // dim,
            num_blocks=num_blocks[-1], spectral_heads_ratio=spectral_heads_ratio, spatial_type=spatial_type)

        # Decoder
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_stage, dim_stage // 2, 1, 1, bias=False),
                SpectralFocusedMSAB(
                    dim=dim_stage // 2, num_blocks=num_blocks[stage - 1 - i], dim_head=dim,
                    heads=(dim_stage // 2) // dim, spectral_heads_ratio=spectral_heads_ratio, spatial_type=spatial_type),
            ]))
            dim_stage //= 2

        # Output projection
        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)

        #### activation function
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """
        # Embedding
        fea = self.embedding(x)

        # Encoder
        fea_encoder = []
        for (MSAB, FeaDownSample) in self.encoder_layers:
            fea = MSAB(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        # Bottleneck
        fea = self.bottleneck(fea)

        # Decoder
        for i, (FeaUpSample, Fution, LeWinBlcok) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.stage - 1 - i]], dim=1))
            fea = LeWinBlcok(fea)

        # Mapping
        out = self.mapping(fea) + x

        return out


class SpectralFocusedMST_Plus_Plus(nn.Module):
    """
    光谱专注的MST++网络 - 专门为高光谱重建优化
    """

    def __init__(self, in_channels=3, out_channels=31, n_feat=31, stage=3,
                 spectral_heads_ratio=2.0,spatial_type='conv'):
        super(SpectralFocusedMST_Plus_Plus, self).__init__()
        self.stage = stage
        self.conv_in = nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=(3 - 1) // 2, bias=False)

        # 使用光谱专注的MST模块
        modules_body = [SpectralFocusedMST(dim=31, stage=2, num_blocks=[1, 1, 1],spatial_type=spatial_type,
                                           spectral_heads_ratio=spectral_heads_ratio) for _ in range(stage)]
        self.body = nn.Sequential(*modules_body)
        self.conv_out = nn.Conv2d(n_feat, out_channels, kernel_size=3, padding=(3 - 1) // 2, bias=False)

    def forward(self, x):
        """
        x: [b,c,h,w]
        return out:[b,c,h,w]
        """
        b, c, h_inp, w_inp = x.shape
        hb, wb = 8, 8
        pad_h = (hb - h_inp % hb) % hb
        pad_w = (wb - w_inp % wb) % wb
        x = F.pad(x, [0, pad_w, 0, pad_h], mode='reflect')
        x = self.conv_in(x)
        h = self.body(x)
        h = self.conv_out(h)
        h += x
        return h[:, :, :h_inp, :w_inp]