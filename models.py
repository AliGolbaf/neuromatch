# -*- coding: utf-8 -*-
"""
NeuroMatch: An AI-powered quantitative 3D brain tumour retrieval system using PostgreSQL

@Written by: Ali Golbaf
"""

################################################################################
################################################################################
""" Libraries """
import torch
import torch.nn as nn

################################################################################
################################################################################
################################################################################
""" Classes """


class Double_Conv_3D(nn.Module):
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size = 3, stride = 1, padding = 1, bias = False),
            nn.InstanceNorm3d(out_channels, affine= True),
            nn.ReLU(),
            
            nn.Conv3d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1, bias = False),
            nn.InstanceNorm3d(out_channels, affine= True),
            nn.ReLU(),
            )
        
    def forward(self, x):
        
        x = self.conv(x)
        
        return x
    
################################################################################  
class DownSample_3D(nn.Module):
    
    def __init__(self):
        super().__init__()
        
        self.pool = nn.MaxPool3d(kernel_size = 2, stride = 2)
        
    def forward(self, x):
        
        x = self.pool(x)
        
        return x
        
################################################################################   
class Upsample_3D(nn.Module):
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.up = nn.ConvTranspose3d(in_channels, out_channels, kernel_size = 2, stride = 2)
    
    def forward(self, x, output_size = None):
        
        x_up = self.up(x, output_size)
        
        return x_up
    
################################################################################  
class Encoder_Block_3D(nn.Module):
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        
        self.encoder = Double_Conv_3D(in_channels, out_channels)
        
    def forward(self, x):
        
        x_skip = self.encoder(x)
                
        return x_skip

################################################################################  
class Decoder_Block_3D(nn.Module):
    
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        
        self.decoder = Double_Conv_3D(in_channels  + skip_channels , out_channels)
        
    def forward(self, x, x_skip):
        
        x = torch.cat((x, x_skip), dim = 1)
        x = self.decoder(x)
        
        return x

################################################################################
class UNet_3D(nn.Module):
    
    def __init__(self, in_channels = 4, out_channels = 4, base_channel = 32):
        super().__init__()
        
        c = base_channel
        
        # Encoder blocks
        self.encoder_01 = Encoder_Block_3D(in_channels, c)
        self.encoder_02 = Encoder_Block_3D(c, c * 2)
        self.encoder_03 = Encoder_Block_3D(c * 2, c * 4)
        self.encoder_04 = Encoder_Block_3D(c * 4, c * 8)
        
        # Downsampling
        self.down = DownSample_3D()
        
        # Bottleneck
        self.bottleneck = Encoder_Block_3D(c * 8, c * 16)
        
        # Upsampling
        self.up_04 = Upsample_3D(c * 16, c * 8)
        self.up_03 = Upsample_3D(c * 8, c * 4)
        self.up_02 = Upsample_3D(c * 4, c * 2)
        self.up_01 = Upsample_3D(c * 2, c)
        
        # Decoder blocks
        self.decoder_04 = Decoder_Block_3D(c * 8, c * 8, c * 8)
        self.decoder_03 = Decoder_Block_3D(c * 4, c * 4, c * 4)
        self.decoder_02 = Decoder_Block_3D(c * 2, c * 2, c * 2)
        self.decoder_01 = Decoder_Block_3D(c , c , c )
        
        # Output layer
        self.output = nn.Conv3d(c, out_channels, kernel_size = 1)
        
    def forward(self, x):
        
        # Encoder path
        x_skip_01 = self.encoder_01(x)
        x_down_01 = self.down(x_skip_01)
        
        x_skip_02 = self.encoder_02(x_down_01)
        x_down_02 = self.down(x_skip_02)
        
        x_skip_03 = self.encoder_03(x_down_02)
        x_down_03 = self.down(x_skip_03)
        
        x_skip_04 = self.encoder_04(x_down_03)
        x_down_04 = self.down(x_skip_04)
        
        # Bottleneck
        x_bottleneck = self.bottleneck(x_down_04)
        
        # Decoder path
        x_up_04 = self.up_04(x_bottleneck, output_size = x_skip_04.shape[2:])
        x_decoder_04 = self.decoder_04(x_up_04, x_skip_04)
        
        x_up_03 = self.up_03(x_decoder_04, output_size = x_skip_03.shape[2:])
        x_decoder_03 = self.decoder_03(x_up_03, x_skip_03)
        
        x_up_02 = self.up_02(x_decoder_03, output_size = x_skip_02.shape[2:])
        x_decoder_02 = self.decoder_02(x_up_02, x_skip_02)
        
        x_up_01 = self.up_01(x_decoder_02, output_size = x_skip_01.shape[2:])
        x_decoder_01 = self.decoder_01(x_up_01, x_skip_01)
        
        # Segmentation logits
        x_output = self.output(x_decoder_01)
        
        return x_output
        
    
################################################################################
################################################################################
if __name__ == "__main__":
    
    x_input = torch.randn(1, 4, 128, 128, 128)
    
    # Encoder
    encoder_01 = Encoder_Block_3D(in_channels = 4, out_channels = 32) 
    down_01 = DownSample_3D()
    
    
    x_skip_01 = encoder_01(x_input)
    x_down_01 = down_01(x_skip_01)
    
    # Decoder
    up_01 = Upsample_3D(32, 32)
    decoder_01 = Decoder_Block_3D(32, 32, 32)
    
    x_up_01 = up_01(x_down_01)
    x_decoder_01 = decoder_01(x_up_01, x_skip_01)

    
    print("x_Skip_01", x_skip_01.shape)
    print("x_down_01", x_down_01.shape)
    print("x_up_01", x_up_01.shape)   
    print("x_decoder_01", x_decoder_01.shape)
    
    # Check the 3D U-Net
    model = UNet_3D(in_channels= 4, out_channels= 4, base_channel = 32)
    
    x_seg = model(x_input)
    
    print("x_seg: ", x_seg.shape)