from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F
from .vendor.ace_network import Regressor
from .vendor.model_unet import PTModel
from .vendor.recon import ReconDecoder


def read_weights(path):
    if not path:
        raise ValueError("Missing checkpoint path")
    w = torch.load(Path(path), map_location="cpu", weights_only=True)
    return {(k[7:] if k.startswith("module.") else k): v for k, v in w.items()}


def regressor(cfg, mean):
    enc = read_weights(cfg.encoder)
    if cfg.head and cfg.head != "new_case":
        return Regressor.create_from_split_state_dict(enc, read_weights(cfg.head))
    return Regressor.create_from_encoder(enc, mean, 1, True)


def gray(rgb):
    weights = rgb.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    return ((rgb * weights).sum(1, keepdim=True) - 0.4) / 0.25


def resize(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


class Decoder(ReconDecoder):
    """Decode through scale 2 only."""

    def __init__(self):
        super().__init__(num_ch_enc=[512])

    def forward(self, x):
        for i in (4, 3, 2):
            x = self.convs["upconv", i, 0](x)
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            x = self.convs["upconv", i, 1](x)
        return self.convs["dispconv", 2](x)


class Localizer(nn.Module):
    def __init__(self, cfg, net):
        super().__init__()
        self.cfg = cfg
        self.net = net
        self.net.encoder.eval().requires_grad_(False)
        self.decoder = PTModel() if cfg.refinement == "unet" else Decoder()
        if cfg.decoder and cfg.decoder != "fresh":
            self.decoder.load_state_dict(read_weights(cfg.decoder))

    def reconstruct(self, images):
        if self.cfg.refinement == "unet":
            x = resize(images, (self.cfg.unet_height, self.cfg.refine_size))
            # Convert BGR output to RGB.
            return self.decoder(x).flip(1)
        return self.decoder(self.net.encoder(gray(images)))

    def forward(self, images):
        restored = self.reconstruct(images)
        if self.cfg.refinement == "ace":
            return self.net(restored)
        restored = resize(restored, images.shape[-2:]).clamp(0, 1)
        return self.net(gray(restored))
