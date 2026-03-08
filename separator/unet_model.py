"""
AudioFX Studio — U-Net Model for Audio Source Separation
A custom encoder-decoder architecture with skip connections
that operates on magnitude spectrograms to predict vocal/instrument masks.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double convolution block: Conv → BN → ReLU → Conv → BN → ReLU"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x):
        return self.block(x)


class Encoder(nn.Module):
    """Encoder path: series of ConvBlocks with MaxPool downsampling."""
    
    def __init__(self, channels=(1, 16, 32, 64, 128)):
        super().__init__()
        self.blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        for i in range(len(channels) - 1):
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))
            if i < len(channels) - 2:
                self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
    
    def forward(self, x):
        skip_connections = []
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.pools):
                skip_connections.append(x)
                x = self.pools[i](x)
        return x, skip_connections


class Decoder(nn.Module):
    """Decoder path: series of upsampling + ConvBlocks with skip connections."""
    
    def __init__(self, channels=(128, 64, 32, 16)):
        super().__init__()
        self.upconvs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        
        for i in range(len(channels) - 1):
            self.upconvs.append(
                nn.ConvTranspose2d(channels[i], channels[i + 1], kernel_size=2, stride=2)
            )
            self.blocks.append(ConvBlock(channels[i], channels[i + 1]))
    
    def forward(self, x, skip_connections):
        for i in range(len(self.upconvs)):
            x = self.upconvs[i](x)
            skip = skip_connections[-(i + 1)]
            
            # Handle size mismatch from odd dimensions
            if x.shape != skip.shape:
                diff_h = skip.shape[2] - x.shape[2]
                diff_w = skip.shape[3] - x.shape[3]
                x = nn.functional.pad(x, [0, diff_w, 0, diff_h])
            
            x = torch.cat([skip, x], dim=1)
            x = self.blocks[i](x)
        return x


class UNet(nn.Module):
    """
    U-Net for Audio Source Separation.
    
    Input:  Magnitude spectrogram (batch, 1, freq_bins, time_frames)
    Output: Soft mask (batch, 1, freq_bins, time_frames) in [0, 1]
    
    The mask is applied to the input spectrogram to isolate the target source.
    """
    
    def __init__(self, in_channels=1, out_channels=1, features=(16, 32, 64, 128)):
        super().__init__()
        
        encoder_channels = (in_channels,) + tuple(features)
        decoder_channels = tuple(reversed(features))
        
        self.encoder = Encoder(channels=encoder_channels)
        self.decoder = Decoder(channels=decoder_channels)
        
        # Final 1x1 convolution to produce mask
        self.final_conv = nn.Sequential(
            nn.Conv2d(features[0], out_channels, kernel_size=1),
            nn.Sigmoid()  # Output mask in [0, 1]
        )
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Magnitude spectrogram tensor (B, 1, F, T)
            
        Returns:
            Soft mask tensor (B, 1, F, T)
        """
        bottleneck, skip_connections = self.encoder(x)
        decoded = self.decoder(bottleneck, skip_connections)
        mask = self.final_conv(decoded)
        return mask


def create_unet(device="cpu"):
    """Create a U-Net model and move to specified device."""
    model = UNet(in_channels=1, out_channels=1)
    model = model.to(device)
    return model


def predict_mask(model, spectrogram: torch.Tensor, device="cpu") -> torch.Tensor:
    """
    Predict vocal mask from magnitude spectrogram.
    
    Args:
        model: Trained U-Net model
        spectrogram: Magnitude spectrogram (F, T) numpy array or tensor
        device: Device to run inference on
    
    Returns:
        Predicted mask (F, T) as numpy array
    """
    model.eval()
    
    if not isinstance(spectrogram, torch.Tensor):
        spectrogram = torch.FloatTensor(spectrogram)
    
    # Add batch and channel dimensions: (F, T) → (1, 1, F, T)
    if spectrogram.dim() == 2:
        spectrogram = spectrogram.unsqueeze(0).unsqueeze(0)
    
    # Pad to make dimensions divisible by 16 (for U-Net pooling)
    _, _, h, w = spectrogram.shape
    pad_h = (16 - h % 16) % 16
    pad_w = (16 - w % 16) % 16
    if pad_h > 0 or pad_w > 0:
        spectrogram = nn.functional.pad(spectrogram, [0, pad_w, 0, pad_h])
    
    spectrogram = spectrogram.to(device)
    
    with torch.no_grad():
        mask = model(spectrogram)
    
    # Remove padding
    mask = mask[:, :, :h, :w]
    
    return mask.squeeze().cpu().numpy()
