"""The small upscaling network, and the discriminator for optional adversarial training."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm


class Compact(nn.Module):
    """SRVGGNetCompact from Real-ESRGAN (BSD-3-Clause, Copyright (c) 2021, Xintao Wang)."""

    def __init__(self, features=64, layers=32, scale=4):
        super().__init__()
        self.scale = scale
        body = [nn.Conv2d(3, features, 3, 1, 1), nn.PReLU(features)]
        for _ in range(layers):
            body += [nn.Conv2d(features, features, 3, 1, 1), nn.PReLU(features)]
        self.body = nn.ModuleList(body + [nn.Conv2d(features, 3 * scale * scale, 3, 1, 1)])
        self.upsampler = nn.PixelShuffle(scale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return self.upsampler(out) + F.interpolate(x, scale_factor=self.scale, mode='nearest')


def load_compact(path):
    """Loads a checkpoint, the size of the network is taken from its weights."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    state = state.get('params_ema', state.get('params', state))
    last = max(int(k.split('.')[1]) for k in state)
    scale = round((state[f'body.{last}.weight'].shape[0] / 3) ** 0.5)
    model = Compact(state['body.0.weight'].shape[0], last // 2 - 1, scale)
    model.load_state_dict(state)
    return model


class Discriminator(nn.Module):
    """A small U-Net which judges every pixel. It sees the reduced picture too, so detail has to fit it."""

    def __init__(self, n=48):
        super().__init__()

        def conv(a, b, size, stride):
            return spectral_norm(nn.Conv2d(a, b, size, stride, 1, bias=False))

        self.first = nn.Conv2d(6, n, 3, 1, 1)
        self.down = nn.ModuleList([conv(n, 2 * n, 4, 2), conv(2 * n, 4 * n, 4, 2), conv(4 * n, 8 * n, 4, 2)])
        self.up = nn.ModuleList([conv(8 * n, 4 * n, 3, 1), conv(4 * n, 2 * n, 3, 1), conv(2 * n, n, 3, 1)])
        self.last = nn.Sequential(conv(n, n, 3, 1), nn.LeakyReLU(0.2), nn.Conv2d(n, 1, 3, 1, 1))

    def forward(self, x, small):
        x = torch.cat([x, F.interpolate(small, scale_factor=4, mode='bilinear', align_corners=False)], 1)
        x = F.leaky_relu(self.first(x), 0.2)
        skipped = []
        for layer in self.down:
            skipped.append(x)
            x = F.leaky_relu(layer(x), 0.2)
        for layer in self.up:
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
            x = F.leaky_relu(layer(x), 0.2) + skipped.pop()
        return self.last(x)
