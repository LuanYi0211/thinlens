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


# 在MST_Plus_Plus.py文件中替换SpectralSpatialMSA模块

class SpectralGlobalMSA(nn.Module):
    """
    全局光谱注意力 + 局部空间卷积
    核心思想：光谱重建是主要挑战，需要全局相关性建模
    空间调制相对稳定，通过局部卷积有效建模
    """

    def __init__(self, dim, dim_head, heads, reduction_ratio=4):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.dim = dim
        self.reduction_ratio = reduction_ratio

        # 光谱全局注意力 - 主要计算资源分配到这里
        self.spectral_to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.spectral_to_v = nn.Linear(dim, dim_head * heads, bias=False)

        # 光谱注意力缩放因子
        self.spectral_rescale = nn.Parameter(torch.ones(heads, 1, 1))

        # 空间局部处理 - 轻量级卷积
        self.space_conv = nn.Sequential(
            nn.Conv2d(dim, dim // reduction_ratio, 3, 1, 1, groups=dim // reduction_ratio, bias=False),
            GELU(),
            nn.Conv2d(dim // reduction_ratio, dim, 1, 1, bias=False),
        )

        # 输出投影
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)

        # 光谱位置编码
        self.spectral_pos_emb = nn.Sequential(
            nn.Conv1d(dim, dim, 3, 1, 1, bias=False, groups=dim),
            GELU(),
        )

    def forward(self, x_in):
        """
        x_in: [b,h,w,c] - 其中c是光谱维度
        优先处理光谱全局相关性，空间使用轻量局部操作
        return out: [b,h,w,c]
        """
        b, h, w, c = x_in.shape

        # === 阶段1: 光谱全局注意力 (主要计算资源) ===
        # 重塑为 [b, h*w, c] 对每个空间位置的光谱向量做全局注意力
        x_spectral = x_in.reshape(b, h * w, c)

        # 计算光谱Q, K, V
        q_spectral = self.spectral_to_q(x_spectral)  # [b, h*w, dim_head*heads]
        k_spectral = self.spectral_to_k(x_spectral)
        v_spectral = self.spectral_to_v(x_spectral)

        # 重排为多头格式
        q_s, k_s, v_s = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.num_heads),
                            (q_spectral, k_spectral, v_spectral))

        # 光谱全局注意力计算
        q_s = q_s.transpose(-2, -1)  # [b, heads, d, h*w]
        k_s = k_s.transpose(-2, -1)
        v_s = v_s.transpose(-2, -1)

        q_s = F.normalize(q_s, dim=-1, p=2)
        k_s = F.normalize(k_s, dim=-1, p=2)

        # 全局光谱相关性建模
        attn_spectral = (k_s @ q_s.transpose(-2, -1))  # [b, heads, d, d]
        attn_spectral = attn_spectral * self.spectral_rescale
        attn_spectral = attn_spectral.softmax(dim=-1)

        # 应用光谱注意力
        out_spectral = attn_spectral @ v_s  # [b, heads, d, h*w]
        out_spectral = out_spectral.permute(0, 3, 1, 2)  # [b, h*w, heads, d]
        out_spectral = out_spectral.reshape(b, h * w, self.num_heads * self.dim_head)

        # 投影并重塑回原始形状
        out_spectral = self.proj(out_spectral).view(b, h, w, c)

        # === 阶段2: 空间局部处理 (轻量级) ===
        # 使用深度可分离卷积处理空间局部关系
        x_space = x_in.permute(0, 3, 1, 2)  # [b, c, h, w]
        out_space = self.space_conv(x_space)  # [b, c, h, w]
        out_space = out_space.permute(0, 2, 3, 1)  # [b, h, w, c]

        # === 融合两个分支 ===
        # 光谱全局注意力为主，空间局部处理为辅
        out = out_spectral + 0.3 * out_space  # 可学习的权重更好，这里简化

        # 添加光谱位置编码
        spectral_pos = self.spectral_pos_emb(out.permute(0, 3, 1, 2).reshape(b, c, -1))
        spectral_pos = spectral_pos.reshape(b, c, h, w).permute(0, 2, 3, 1)
        out = out + 0.1 * spectral_pos

        return out


class SpectralGuidedMSA(nn.Module):
    """
    光谱引导的空间注意力
    使用光谱信息来指导空间注意力的计算，减少空间注意力的计算开销
    """

    def __init__(self, dim, dim_head, heads, window_size=4):
        super().__init__()
        self.num_heads = heads
        self.dim_head = dim_head
        self.window_size = window_size

        # 光谱引导的权重生成
        self.spectral_guidance = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),  # 全局光谱池化
            nn.Conv2d(dim, dim // 4, 1),
            GELU(),
            nn.Conv2d(dim // 4, heads * window_size * window_size, 1),
            nn.Sigmoid()
        )

        # 基础空间注意力（简化版）
        self.space_attn = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim, bias=False)

        # 光谱全局处理
        self.spectral_global = nn.Sequential(
            nn.Conv2d(dim, dim, 1, 1),
            GELU(),
            nn.Conv2d(dim, dim, 1, 1)
        )

    def forward(self, x_in):
        b, h, w, c = x_in.shape
        x = x_in.permute(0, 3, 1, 2)  # [b, c, h, w]

        # 生成光谱引导的注意力权重
        guidance = self.spectral_guidance(x)  # [b, heads*window_size^2, 1, 1]
        guidance = guidance.view(b, self.num_heads, self.window_size * self.window_size)

        # 简化空间注意力
        space_attn = self.space_attn(x)

        # 光谱全局处理
        spectral_global = self.spectral_global(x)

        # 融合
        out = space_attn + spectral_global
        out = out.permute(0, 2, 3, 1)  # [b, h, w, c]

        return out


class EfficientSpectralSpatialMSA(nn.Module):
    """
    高效的光谱-空间注意力
    为不同stage提供不同复杂度的注意力机制
    """

    def __init__(self, dim, dim_head, heads, mode='balanced'):
        super().__init__()
        self.mode = mode

        if mode == 'spectral_heavy':
            # 编码器早期：重点处理光谱，轻量空间
            self.attention = SpectralGlobalMSA(dim, dim_head, heads, reduction_ratio=8)
        elif mode == 'balanced':
            # 中间层：平衡处理
            self.attention = SpectralGlobalMSA(dim, dim_head, heads, reduction_ratio=4)
        elif mode == 'spatial_light':
            # 解码器后期：保持光谱，简化空间
            self.attention = SpectralGuidedMSA(dim, dim_head, heads)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def forward(self, x_in):
        return self.attention(x_in)


# 修改EnhancedMSAB以支持新的注意力模式
class EnhancedMSAB(nn.Module):
    """
    增强的多尺度注意力块 - 支持光谱优先的注意力机制
    """

    def __init__(self, dim, dim_head, heads, num_blocks, attention_type='spectral_heavy', stage_index=0):
        super().__init__()
        self.blocks = nn.ModuleList([])
        self.attention_type = attention_type

        # 根据stage索引调整注意力模式
        if stage_index == 0:  # 编码器早期
            mode = 'spectral_heavy'
        elif stage_index == 1:  # 中间层
            mode = 'balanced'
        else:  # 解码器后期
            mode = 'spatial_light'

        for i in range(num_blocks):
            if attention_type == 'spectral_heavy':
                attention_layer = SpectralGlobalMSA(dim=dim, dim_head=dim_head, heads=heads, reduction_ratio=8)
            elif attention_type == 'spectral_balanced':
                attention_layer = SpectralGlobalMSA(dim=dim, dim_head=dim_head, heads=heads, reduction_ratio=4)
            elif attention_type == 'spectral_guided':
                attention_layer = SpectralGuidedMSA(dim=dim, dim_head=dim_head, heads=heads)
            elif attention_type == 'efficient':
                attention_layer = EfficientSpectralSpatialMSA(dim=dim, dim_head=dim_head, heads=heads, mode=mode)
            else:  # 原始注意力
                attention_layer = MS_MSA(dim=dim, dim_head=dim_head, heads=heads)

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


# 修改EnhancedMST以支持stage-wise的注意力配置
class EnhancedMST(nn.Module):
    def __init__(self, in_dim=31, out_dim=31, dim=31, stage=2, num_blocks=[2, 4, 4],
                 attention_types=['spectral_heavy', 'spectral_balanced', 'efficient']):
        super(EnhancedMST, self).__init__()
        self.dim = dim
        self.stage = stage

        self.embedding = nn.Conv2d(in_dim, self.dim, 3, 1, 1, bias=False)

        # Encoder - 早期stage重点处理光谱
        self.encoder_layers = nn.ModuleList([])
        dim_stage = dim
        for i in range(stage):
            attn_type = attention_types[i] if i < len(attention_types) else 'spectral_heavy'
            self.encoder_layers.append(nn.ModuleList([
                EnhancedMSAB(
                    dim=dim_stage, num_blocks=num_blocks[i], dim_head=dim,
                    heads=dim_stage // dim, attention_type=attn_type, stage_index=0),
                nn.Conv2d(dim_stage, dim_stage * 2, 4, 2, 1, bias=False),
            ]))
            dim_stage *= 2

        # Bottleneck - 使用最强的光谱处理能力
        self.bottleneck = EnhancedMSAB(
            dim=dim_stage, dim_head=dim, heads=dim_stage // dim,
            num_blocks=num_blocks[-1], attention_type='spectral_heavy', stage_index=1)

        # Decoder - 逐渐减少光谱处理强度，增加空间重建
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            attn_type = attention_types[stage - 1 - i] if (stage - 1 - i) < len(attention_types) else 'spectral_guided'
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_stage, dim_stage // 2, 1, 1, bias=False),
                EnhancedMSAB(
                    dim=dim_stage // 2, num_blocks=num_blocks[stage - 1 - i], dim_head=dim,
                    heads=(dim_stage // 2) // dim, attention_type=attn_type, stage_index=2),
            ]))
            dim_stage //= 2

        self.mapping = nn.Conv2d(self.dim, out_dim, 3, 1, 1, bias=False)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        # 保持原有的权重初始化
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        # 保持原有的前向传播逻辑
        fea = self.embedding(x)
        fea_encoder = []
        for (MSAB, FeaDownSample) in self.encoder_layers:
            fea = MSAB(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)

        fea = self.bottleneck(fea)

        for i, (FeaUpSample, Fution, LeWinBlcok) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            fea = Fution(torch.cat([fea, fea_encoder[self.stage - 1 - i]], dim=1))
            fea = LeWinBlcok(fea)

        out = self.mapping(fea) + x
        return out

class EnhancedMST_Plus_Plus(nn.Module):
    """
    增强的MST++网络 - 支持光谱优先的注意力机制
    """

    def __init__(self, in_channels=3, out_channels=31, n_feat=31, stage=3,
                 attention_types=['spectral_heavy', 'spectral_balanced', 'efficient']):
        super(EnhancedMST_Plus_Plus, self).__init__()
        self.stage = stage
        self.conv_in = nn.Conv2d(in_channels, n_feat, kernel_size=3, padding=(3 - 1) // 2, bias=False)

        # 使用增强的MST模块，每个stage使用不同的注意力策略
        modules_body = []
        for i in range(stage):
            # 为不同的stage分配不同的注意力配置
            if i == 0:  # 第一个stage：重点处理光谱
                stage_attention_types = ['spectral_heavy', 'spectral_heavy', 'spectral_balanced']
            elif i == 1:  # 第二个stage：平衡处理
                stage_attention_types = ['spectral_balanced', 'efficient', 'efficient']
            else:  # 后续stage：高效处理
                stage_attention_types = ['efficient', 'spectral_guided', 'spectral_guided']

            modules_body.append(
                EnhancedMST(dim=n_feat, stage=2, num_blocks=[1, 1, 1],
                            attention_types=stage_attention_types)
            )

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

# 可选：专门为高光谱重建优化的版本
