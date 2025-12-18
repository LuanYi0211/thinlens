import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import math
import warnings

# 辅助函数和类（保持不变）
# ...（此处省略初始化函数和辅助类，与您提供的代码相同）

class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, first_kernel_size=3, padding='same', stride=1, upsample=False):
        super(ResBlock, self).__init__()
        if upsample:
            self.up = nn.Upsample(scale_factor=2)
            self.conv_up = nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=padding, stride=stride)
        else:
            self.up = None
            self.conv_up = None
        self.con_connection = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False, padding=padding, stride=stride)
        self.conv1 = nn.Conv2d(in_channels, out_channels, first_kernel_size, padding=padding, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.elu = nn.ELU()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=padding)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x, concat_with=None):
        if self.up:
            x = self.up(x)
            x = self.conv_up(x)
        if concat_with is not None:
            x = torch.cat([x, concat_with], dim=1)
        inner_connection = self.con_connection(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.elu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + inner_connection
        x = self.elu(x)
        return x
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


# 新增的空间卷积分支
class SpatialConvBranch(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            GELU(),
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
        )

    def forward(self, x):
        # x: [b, h, w, c]
        x = x.permute(0, 3, 1, 2)  # 转换为 [b, c, h, w]
        x = self.conv_layers(x)
        x = x.permute(0, 2, 3, 1)  # 转回 [b, h, w, c]
        return x

# 修改后的MSAB模块，包含双分支结构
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
                # 双分支：MS_MSA和空间卷积
                MS_MSA(dim=dim, dim_head=dim_head, heads=heads),
                SpatialConvBranch(dim=dim),
                PreNorm(dim, FeedForward(dim=dim))
            ]))

    def forward(self, x):
        """
        x: [b, c, h, w]
        return out: [b, c, h, w]
        """
        x = x.permute(0, 2, 3, 1)  # [b, h, w, c]
        for (msa_branch, spatial_branch, ff) in self.blocks:
            x1 = msa_branch(x)
            x2 = spatial_branch(x)
            x = x + x1 + x2  # 合并两个分支的输出
            x = ff(x) + x     # 前馈网络
        out = x.permute(0, 3, 1, 2)  # 转回 [b, c, h, w]
        return out


class MSAB_HS(nn.Module):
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
# 编码器保持不变，但MSAB模块已修改
class MST_Encoder(nn.Module):
    def __init__(self, in_channels=3, dim=25, stage=3, num_blocks=[2, 4, 4]):
        super(MST_Encoder, self).__init__()
        self.dim = dim
        self.stage = stage

        # 输入投影
        self.embedding = nn.Conv2d(in_channels, self.dim, 3, 1, 1, bias=False)  # 输入通道为1

        # 编码器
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

    def forward(self, x):
        fea = self.embedding(x)
        fea_encoder = []
        for (MSAB_block, FeaDownSample) in self.encoder_layers:
            fea = MSAB_block(fea)
            fea_encoder.append(fea)
            fea = FeaDownSample(fea)
        fea = self.bottleneck(fea)
        return fea, fea_encoder

# 深度解码器，使用专注于空间相关性的模块
# class SpatialBlock(nn.Module):
#     def __init__(self, dim, num_blocks):
#         super(SpatialBlock, self).__init__()
#         layers = []
#         for _ in range(num_blocks):
#             layers.append(nn.Sequential(
#                 nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
#                 nn.ReLU(inplace=True),
#                 nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
#                 nn.ReLU(inplace=True),
#             ))
#         self.block = nn.Sequential(*layers)
#
#     def forward(self, x):
#         return self.block(x)
import torch
import torch.nn as nn
import torch.nn.functional as F

# class ChannelAttention(nn.Module):
#     def __init__(self, in_planes, ratio=16):
#         super(ChannelAttention, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#         self.max_pool = nn.AdaptiveMaxPool2d(1)
#
#         self.fc = nn.Sequential(
#             nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
#             nn.ReLU(),
#             nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         avg_out = self.fc(self.avg_pool(x))
#         max_out = self.fc(self.max_pool(x))
#         out = avg_out + max_out
#         scale = self.sigmoid(out)
#         return x * scale  # 注意这里直接与输入相乘
#
# class SpatialAttention(nn.Module):
#     def __init__(self, kernel_size=7):
#         super(SpatialAttention, self).__init__()
#
#         self.conv = nn.Conv2d(2, 1, kernel_size, padding=(kernel_size-1)//2, bias=False)
#         self.sigmoid = nn.Sigmoid()
#
#     def forward(self, x):
#         # 在通道维度上计算平均和最大值
#         avg_out = torch.mean(x, dim=1, keepdim=True)
#         max_out, _ = torch.max(x, dim=1, keepdim=True)
#         x_cat = torch.cat([avg_out, max_out], dim=1)
#         attention = self.sigmoid(self.conv(x_cat))
#         return x * attention  # 注意这里直接与输入相乘
#
# class CBAMBlock(nn.Module):
#     def __init__(self, in_planes, ratio=16, kernel_size=7):
#         super(CBAMBlock, self).__init__()
#         self.channel_attention = ChannelAttention(in_planes, ratio)
#         self.spatial_attention = SpatialAttention(kernel_size)
#
#     def forward(self, x):
#         x_out = self.channel_attention(x)
#         x_out = self.spatial_attention(x_out)
#         return x_out
#
# class SpatialBlock(nn.Module):
#     def __init__(self, dim, num_blocks):
#         super(SpatialBlock, self).__init__()
#         layers = []
#         for _ in range(num_blocks):
#             layers.append(nn.Sequential(
#                 ResBlock(dim, dim),
#                 CBAMBlock(dim)
#             ))
#         self.block = nn.Sequential(*layers)
#
#     def forward(self, x):
#         return self.block(x)

class SpatialBlock(nn.Module):
    def __init__(self, dim, num_blocks):
        super(SpatialBlock, self).__init__()
        layers = []
        for _ in range(num_blocks):
            layers.append(ResBlock(dim, dim))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)
# class Depth_Decoder(nn.Module):
#     def __init__(self, dim, out_channels, stage=2, num_blocks=[1, 1]):
#         super(Depth_Decoder, self).__init__()
#         self.stage = stage
#         dim_stage = dim
#
#         # 解码器
#         self.decoder_layers = nn.ModuleList([])
#         for i in range(stage):
#             self.decoder_layers.append(nn.ModuleList([
#                 nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
#                 nn.Conv2d(dim_stage , dim_stage // 2, 1, 1, bias=False),  # 注意通道数的变化
#                 SpatialBlock(dim=dim_stage // 2, num_blocks=num_blocks[i]),
#             ]))
#             dim_stage //= 2
#
#         # 输出投影
#         self.mapping_1 = nn.Conv2d(dim_stage, dim_stage//2, 3, 1, 1)
#         self.mapping_2 = nn.Conv2d(dim_stage//2, out_channels, 1, 1, 0)
#         self.activation = nn.Sigmoid()
#
#     def forward(self, fea, fea_encoder):
#         depth_features = []
#         for i, (FeaUpSample, Fusion, spatial_block) in enumerate(self.decoder_layers):
#             fea = FeaUpSample(fea)
#             fea = Fusion(torch.cat([fea, fea_encoder[self.stage - 1 - i]], dim=1))
#             fea = spatial_block(fea)
#             depth_features.append(fea)
#         out = self.mapping_1(fea)
#         out = self.mapping_2(out)
#         out = 0.3+2*self.activation(out)
#         return out, depth_features
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1

        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # 在通道维度上计算最大值和平均值
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        # 拼接后经过卷积和激活函数
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

# 光谱解码器，保持原有设计
class MST_Decoder(nn.Module):
    def __init__(self, dim, out_channels, stage=3, n_fea=25, num_blocks=[2, 2]):
        super(MST_Decoder, self).__init__()
        self.stage = stage

        dim_stage = dim

        # 解码器
        self.decoder_layers = nn.ModuleList([])
        for i in range(stage):
            self.decoder_layers.append(nn.ModuleList([
                nn.ConvTranspose2d(dim_stage, dim_stage // 2, stride=2, kernel_size=2, padding=0, output_padding=0),
                nn.Conv2d(dim_stage + dim_stage // 2, dim_stage // 2, 1, 1, bias=False),
                MSAB_HS(
                    dim=dim_stage // 2, num_blocks=num_blocks[i], dim_head=n_fea,
                    heads=(dim_stage // 2) // n_fea),
            ]))
            dim_stage //= 2

        # 输出投影
        self.mapping = nn.Conv2d(dim_stage, out_channels, 3, 1, 1, bias=False)
        self.activation = nn.Sigmoid()

    def forward(self, fea, fea_encoder, depth_features=None):
        for i, (FeaUpSample, Fusion, MSAB_block) in enumerate(self.decoder_layers):
            fea = FeaUpSample(fea)
            # 融合编码器特征和来自深度解码器的特征
            if depth_features is not None:
                depth_fea = depth_features[i]
                fea = Fusion(torch.cat([fea, fea_encoder[self.stage - 1 - i], depth_fea], dim=1))
            else:
                fea = Fusion(fea, fea_encoder[self.stage - 1 - i])
            fea = MSAB_block(fea)
        out = self.mapping(fea)
        out = self.activation(out)
        return out

# 主模型，整合编码器和解码器


class MST(nn.Module):
    def __init__(self, in_channels=3, hs_channels=31, n_feat=32, stage=2):
        super(MST, self).__init__()
        self.encoder = MST_Encoder(dim=n_feat, in_channels=in_channels, stage=stage, num_blocks=[3, 3, 4])
        self.hs_decoder = MST_Decoder(dim=n_feat * (2 ** stage), n_fea=n_feat, out_channels=hs_channels, stage=stage, num_blocks=[3, 3])

    def forward(self, x):
        fea, fea_encoder = self.encoder(x)
        hs_output = self.hs_decoder(fea, fea_encoder)
        return hs_output
