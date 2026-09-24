"""Conditional 2D U-Net with a lossless vector/grid interface for CCED."""

import torch
from torch import nn

from guided_diffusion.unet import UNetModel


class VectorUNet2D(nn.Module):
    """Keep [B,1,1,16] diffusion states; reshape only inside the denoiser."""

    def __init__(self, model_channels=32, channel_mult=(1, 2, 4), num_res_blocks=1):
        super().__init__()
        self.unet = UNetModel(
            image_size=4, in_channels=1, out_channels=1,
            model_channels=model_channels, channel_mult=tuple(channel_mult),
            num_res_blocks=num_res_blocks, attention_resolutions=(),
            dims=2, num_classes=1, dropout=0.0, num_heads=1,
            use_checkpoint=False, use_fp16=False,
        )

    def forward(self, x, timesteps, classes=None):
        if tuple(x.shape[1:]) != (1, 1, 16):
            raise ValueError('CCED 2D U-Net requires input shape [B,1,1,16]')
        if classes is None:
            raise ValueError('CCED 2D U-Net requires a continuous condition')
        condition = torch.as_tensor(classes, device=x.device, dtype=x.dtype).reshape(len(x), 1)
        prediction = self.unet(x.reshape(len(x), 1, 4, 4), timesteps, y=condition)
        return prediction.reshape_as(x)
