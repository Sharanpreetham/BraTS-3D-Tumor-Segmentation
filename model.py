import torch
import torch.nn as nn

class UNet3D(nn.Module):
    def __init__(self, in_channels=1, out_channels=4):
        super(UNet3D, self).__init__()
        
        # 1. ENCODER (Downsampling)
        self.enc1 = self.conv_block(in_channels, 16)
        self.enc2 = self.conv_block(16, 32)
        self.pool = nn.MaxPool3d(kernel_size=2, stride=2)
        
        # 2. BOTTLENECK
        self.bottleneck = self.conv_block(32, 64)
        
        # 3. DECODER (Upsampling)
        self.up2 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec2 = self.conv_block(64, 32) # 32 (up) + 32 (skip) = 64
        
        self.up1 = nn.ConvTranspose3d(32, 16, kernel_size=2, stride=2)
        self.dec1 = self.conv_block(32, 16) # 16 (up) + 16 (skip) = 32
        
        # 4. FINAL OUTPUT (4 classes for BraTS: Background, Edema, Non-enhancing, Enhancing)
        self.final = nn.Conv3d(16, out_channels, kernel_size=1)

    def conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_c, out_c, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Encoder + Skip connections
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        
        # Bottleneck
        b = self.bottleneck(self.pool(e2))
        
        # Decoder
        d2 = self.up2(b)
        d2 = torch.cat((d2, e2), dim=1) # The Skip Connection
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1) # The Skip Connection
        d1 = self.dec1(d1)
        
        return self.final(d1)

# ==========================================
# TEST BLOCK: Prove the 4-Channel model works
# ==========================================
if __name__ == "__main__":
    # Test with a dummy 4-Channel 64x64x64 patch
    print("Testing the Multi-Modal 3D U-Net...")
    model = UNet3D(in_channels=4, out_channels=4)
    
    # Shape: [Batch_Size, Channels, Depth, Height, Width]
    dummy_input = torch.randn(1, 4, 64, 64, 64) 
    
    output = model(dummy_input)
    print(f"Success! Input Shape: {dummy_input.shape}")
    print(f"Success! Output Mask Shape: {output.shape}") # Should be [1, 4, 64, 64, 64]