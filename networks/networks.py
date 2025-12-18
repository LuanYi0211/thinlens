import torch
import torch.nn as nn

class Double_conv_3d(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv_3d = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, 3, padding = 1),
            nn.ReLU(inplace = True),
            nn.Conv3d(out_channels, out_channels, 3, padding = 1),
            nn.ReLU(inplace = True)
            )

    def forward(self, x):
        return self.double_conv_3d(x)

class Unet_3d(nn.Module):

    def __init__(self, input_channel_num, output_channel_num):
        super(Unet_3d, self).__init__()

        self.conv2d = nn.Conv2d(in_channels = input_channel_num, out_channels = 31, kernel_size = 3, padding=1)
        self.down1 = Double_conv_3d(1, 32)
        self.down2 = Double_conv_3d(32, 64)
        self.down3 = Double_conv_3d(64, 128)

        self.pool = nn.MaxPool3d(2)
        self.upsample1 = nn.Sequential(
            nn.ConvTranspose3d(128, 64, kernel_size = 2, stride = 2),
            nn.Conv3d(64, 64, kernel_size = (2,1,1), padding = (1,0,0)), #使用这一层让奇数输入层对齐
            nn.ReLU(inplace = True)
            )
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose3d(64, 32, kernel_size = 2, stride = 2),
            nn.Conv3d(32, 32, kernel_size = (2,1,1), padding = (1,0,0)), #使用这一层让奇数输入层对齐
            nn.ReLU(inplace = True)
            )

        self.up1 = Double_conv_3d(128, 64)
        self.up2 = Double_conv_3d(64, 32)

        self.conv_last = nn.Conv3d(32, output_channel_num, kernel_size = 1)
        self.afn_last = nn.Tanh()
        
        # self.finaldownsample = nn.Sequential(
        #     nn.Conv3d(1, 1, kernel_size = (2,1,1), stride = (1,1,1), padding = (0,0,0)),
        #     nn.ReLU(inplace = True)
        #     )


    def forward(self, x):
        x = self.conv2d(x)
        inputs = x.unsqueeze(1) #bs,1,31,256,256 #bs,1,27,256,256
        # print('Input size',inputs.size())

        conv1 = self.down1(inputs)#bs,32,31,256,256      #bs,32,28,256,256
        x = self.pool(conv1)#bs,32,15,128,128       #bs,32,14,128,128
        conv2 = self.down2(x)#bs,64,15,128,128      #bs,64,14,128,128
        x = self.pool(conv2)#bs,64,7,64,64          #bs,64,7,64,64
        conv3 = self.down3(x)#bs,128,7,64,64        #bs,128,7,64,64

        x = self.upsample1(conv3)#bs,64,15,128,128  #bs,64,15,128,128
        x = torch.cat([x, conv2], dim=1)#bs,128,15,128,128

        x = self.up1(x)#bs,64,15,128,128

        x = self.upsample2(x)#bs,32,31,256,256
        x = torch.cat([x, conv1], dim=1)#bs,64,31,256,256

        x = self.up2(x)#bs,32,31,256,256

        x = self.conv_last(x)#bs,out_channels,31,256,256
        x = self.afn_last(x)

        out = x + inputs
        out = out.squeeze(1)
        # out1 = self.finaldownsample(out)

        return out


class double_conv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super(double_conv, self).__init__()
        self.d_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.d_conv(x)
        return x

class Unet(nn.Module):

    def __init__(self,in_ch, out_ch):
        super(Unet, self).__init__()
        self.dconv_up_sample = DoubleConv(in_ch, 31)        
        self.dconv_down1 = DoubleConv(31, 32)
        self.dconv_down2 = DoubleConv(32, 64)
        self.dconv_down3 = DoubleConv(64, 128)       

        self.maxpool = nn.MaxPool2d(2)
        self.upsample2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            #nn.Conv2d(64, 64, (1,2), padding=(0,1)),
            nn.ReLU(inplace=True)
        )
        self.upsample1 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True)
        )
        self.dconv_up2 = DoubleConv(64 + 64, 64)
        self.dconv_up1 = DoubleConv(32 + 32, 32)
        
        self.conv_last = nn.Conv2d(32, out_ch, 1)
        self.afn_last = nn.Tanh()
        
        
        
    def forward(self, x):
        inputs = self.dconv_up_sample(x)#in_ch, 256, 256 


        # print('input size', inputs.size())
        conv1 = self.dconv_down1(inputs)#32, 256, 256 
        # print('conv1 size', conv1.size())
        x = self.maxpool(conv1)#32, 128, 128
        # print('x size', x.size())
        conv2 = self.dconv_down2(x)#64, 128, 128
        x = self.maxpool(conv2)#64, 64, 64
        conv3 = self.dconv_down3(x)#128, 64, 64

        
        x = self.upsample2(conv3)#64, 128, 128
        x = torch.cat([x, conv2], dim=1)#128, 128, 128
        
        x = self.dconv_up2(x)#64, 128, 128
        x = self.upsample1(x)#32, 256, 256
        x = torch.cat([x, conv1], dim=1)#64, 256, 256     

        x = self.dconv_up1(x)#32, 256, 256
        
        x = self.conv_last(x)#out_ch, 256, 256
        x = self.afn_last(x)
        # print('x size', x.size())
        out = x + inputs
        
        return out

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)
    

class normal_res_conv_block(nn.Module):

    def __init__(self, in_channels, k_channels):
        super(normal_res_conv_block, self).__init__()
        
        self.block_conv = nn.Sequential(
            
            nn.Conv2d(in_channels, k_channels, 3, padding=1),
            nn.BatchNorm2d(k_channels),
            nn.ELU(),
            
            nn.Conv2d(k_channels, k_channels, 3, padding=1),
            nn.BatchNorm2d(k_channels),
        )
    def forward(self, input_data):
        x = self.block_conv(input_data)
        return x


class first_res_conv_block(nn.Module):

    def __init__(self, in_channels, k_channels):
        super(first_res_conv_block, self).__init__()
        
        self.block_conv = nn.Sequential(
            
            nn.Conv2d(in_channels, k_channels, 7, padding=3),
            nn.BatchNorm2d(k_channels),
            nn.ELU(),
            
            nn.Conv2d(k_channels, k_channels, 3, padding=1),
            nn.BatchNorm2d(k_channels),
        )
    def forward(self, input_data):
        x = self.block_conv(input_data)
        return x



class Res_Unet(nn.Module):

    # 内部权重没有初始化
    
    def __init__(self, in_ch, out_ch):
        super(Res_Unet, self).__init__()
        self.maxpool = nn.MaxPool2d(2) 
        self.upsample = nn.Upsample(scale_factor=2)
        self.elu = nn.ELU()
        
        # downsample
        self.conv_1 = nn.Conv2d(in_ch, 32, 1)  
        self.res_block_1 = first_res_conv_block(in_ch, 32) 
        

        self.conv_2 = nn.Conv2d(32, 64, 1) 
        self.res_block_2 = normal_res_conv_block(32, 64) 

        self.conv_3 = nn.Conv2d(64, 128, 1) 
        self.res_block_3 = normal_res_conv_block(64, 128) 

        self.conv_4 = nn.Conv2d(128, 256, 1) 
        self.res_block_4 = normal_res_conv_block(128, 256) 

        self.conv_5 = nn.Conv2d(256, 512, 1) 
        self.res_block_5 = normal_res_conv_block(256, 512) 

        self.conv_6 = nn.Conv2d(512, 1024, 1) 
        self.res_block_6 = normal_res_conv_block(512, 1024) 

        self.conv_7 = nn.Conv2d(1024, 2048, 1) 
        self.res_block_7 = normal_res_conv_block(1024, 2048) 

        # upsample
        

        self.conv_8 = nn.Conv2d(2048, 1024, 1)
        self.res_block_8 = normal_res_conv_block(2048, 1024) # bs, 1024, 16, 16

        self.conv_9 = nn.Conv2d(1024, 512, 1)
        self.res_block_9 = normal_res_conv_block(1024, 512) 

        self.conv_10 = nn.Conv2d(512, 256, 1)
        self.res_block_10 = normal_res_conv_block(512, 256) 

        self.conv_11 = nn.Conv2d(256, 128, 1)
        self.res_block_11 = normal_res_conv_block(256, 128) 

        self.conv_12 = nn.Conv2d(128, 64, 1)
        self.res_block_12 = normal_res_conv_block(128, 64) 

        self.conv_13 = nn.Conv2d(64, 32, 1)
        self.res_block_13 = normal_res_conv_block(64, 32) 

        self.final_conv = nn.Conv2d(32, out_ch, 1)
        self.activation = nn.Sigmoid()


    def forward(self, input):
        inner_connection_1 = self.conv_1(input) # (bs 32 512 512)
        
        x = self.res_block_1(input)             # (bs 32 512 512)
        # print('x: ', x.size())
        x = x + inner_connection_1              # (bs 32 512 512)
        long_connection_1 = self.elu(x)         # (bs 32 512 512)
        x = self.maxpool(long_connection_1)     # (bs 32 256 256)

        inner_connection_2 = self.conv_2(x)     # (bs 64 256 256)
        x = self.res_block_2(x)                 # (bs 64 256 256)
        x = x + inner_connection_2              # (bs 64 256 256)
        long_connection_2 = self.elu(x)         # (bs 64 256 256)
        x = self.maxpool(long_connection_2)     # (bs 64 128 128)

        inner_connection_3 = self.conv_3(x)     # (bs 128 128 128)
        x = self.res_block_3(x)                 # (bs 128 128 128)
        x = x + inner_connection_3              # (bs 128 128 128)
        long_connection_3 = self.elu(x)         # (bs 128 128 128)
        x = self.maxpool(long_connection_3)     # (bs 128 64 64)

        inner_connection_4 = self.conv_4(x)     # (bs 256 64 64)
        x = self.res_block_4(x)                 # (bs 256 64 64)
        x = x + inner_connection_4              # (bs 256 64 64)
        long_connection_4 = self.elu(x)         # (bs 256 64 64)
        x = self.maxpool(long_connection_4)     # (bs 256 32 32)

        inner_connection_5 = self.conv_5(x)     # (bs 512 32 32)
        x = self.res_block_5(x)                 # (bs 512 32 32)
        x = x + inner_connection_5              # (bs 512 32 32)
        long_connection_5 = self.elu(x)         # (bs 512 32 32)
        x = self.maxpool(long_connection_5)     # (bs 512 16 16)


        inner_connection_6 = self.conv_6(x)     # (bs 1024 16 16)
        x = self.res_block_6(x)                 # (bs 1024 16 16)
        x = x + inner_connection_6              # (bs 1024 16 16)
        long_connection_6 = self.elu(x)         # (bs 1024 16 16)
        x = self.maxpool(long_connection_6)     # (bs 1024 8 8)


        inner_connection_7 = self.conv_7(x)     # (bs 2048 8 8)
        x = self.res_block_7(x)                 # (bs 2048 8 8)
        x = x + inner_connection_7              # (bs 2048 8 8)
        x = self.elu(x)                         # (bs 2048 8 8)

        x = self.upsample(x)                    # (bs 2048 16 16)
        x = self.conv_8(x)                      # (bs 1024 16 16)
        x = torch.cat([x, long_connection_6], dim=1)    # (bs 2048 16 16)
        inner_connection_8 = self.conv_8(x)     # (bs 1024 16 16)
        x = self.res_block_8(x)                 # (bs 1024 16 16)
        x = inner_connection_8 + x              # (bs 1024 16 16)
        x = self.elu(x)

        
        x = self.upsample(x)                    # (bs 1024 32 32)
        x = self.conv_9(x)                      # (bs 512 32 32)
        x = torch.cat([x, long_connection_5], dim=1)    # (bs 1024 32 32)
        inner_connection_9 = self.conv_9(x)     # (bs 512 32 32)
        x = self.res_block_9(x)                 # (bs 512 32 32)
        x = inner_connection_9 + x              # (bs 512 32 32)
        x = self.elu(x)


        x = self.upsample(x)                    # (bs 512 64 64)
        x = self.conv_10(x)                      # (bs 256 64 64 )
        x = torch.cat([x, long_connection_4], dim=1)    # (bs 512 64 64)
        inner_connection_10 = self.conv_10(x)     # (bs 256 64 64)
        x = self.res_block_10(x)                 # (bs 256 64 64)
        x = inner_connection_10 + x              # (bs 256 64 64)
        x = self.elu(x)

        x = self.upsample(x)                    # (bs 256 128 128)
        x = self.conv_11(x)                      # (bs 128 128 128)
        x = torch.cat([x, long_connection_3], dim=1)    # (bs 256 128 128)
        inner_connection_11 = self.conv_11(x)     # (bs 128 128 128)
        x = self.res_block_11(x)                 # (bs 128 128 128)
        x = inner_connection_11 + x              # (bs 128 128 128)
        x = self.elu(x)

        x = self.upsample(x)                    # (bs 128 256 256)
        x = self.conv_12(x)                      # (bs 64 256 256)
        x = torch.cat([x, long_connection_2], dim=1)    # (bs 128 256 256)
        inner_connection_12 = self.conv_12(x)     # (bs 64 256 256)
        x = self.res_block_12(x)                 # (bs 64 256 256)
        x = inner_connection_12 + x              # (bs 64 256 256)
        x = self.elu(x)

        x = self.upsample(x)                    # (bs 64 512 512)
        x = self.conv_13(x)                      # (bs 32 512 512)
        x = torch.cat([x, long_connection_1], dim=1)    # (bs 64 512 512)
        inner_connection_13 = self.conv_13(x)     # (bs 32 512 512)
        x = self.res_block_13(x)                 # (bs 32 512 512)
        x = inner_connection_13 + x              # (bs 32 512 512)
        x = self.elu(x)

        x = self.final_conv(x)
        x = self.activation(x)


        return x


