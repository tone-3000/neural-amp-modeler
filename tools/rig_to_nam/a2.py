"""Differentiable 48 kHz mono A2, in NeuralAmpModelerCore weight order."""

import math

import torch
from torch import nn
from torch.nn import functional as F


DILATIONS = [1, 3, 7, 17, 41, 101, 239] * 2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]
KERNELS = [6] * 14 + [15, 15] + [6] * 7
HISTORY = sum((k - 1) * d for k, d in zip(KERNELS, DILATIONS)) + 15
RATE = 48000
VERSION = "0.7.0"  # NAM/get_dsp.h, LATEST_FULLY_SUPPORTED_NAM_FILE_VERSION


def validate(model):
    """Match the fast-path shape in NAM/standard/a2/model.cpp, not just weight count."""
    conf = model["config"]
    layer, = conf["layers"]
    c = layer["channels"]
    head = layer["head"]
    if not (
        model.get("version") == VERSION and model["architecture"] == "WaveNet"
        and model["sample_rate"] == RATE
        and conf.get("in_channels", 1) == 1 and conf.get("head") is None
        and conf.get("condition_dsp") is None and math.isfinite(conf["head_scale"])
        and layer["input_size"] == layer["condition_size"] == 1
        and c == layer["bottleneck"] and c in (3, 8)
        and layer["dilations"] == DILATIONS and layer["kernel_sizes"] == KERNELS
        and len(layer["activation"]) == len(KERNELS)
        and all(a["type"] == "LeakyReLU" and abs(a["negative_slope"] - 0.01) < 1e-8
                for a in layer["activation"])
        and layer.get("gating_mode") in (None, ["none"] * len(KERNELS))
        and not layer.get("gated") and layer.get("slimmable") is None
        and layer.get("secondary_activation") in (None, [None] * len(KERNELS))
        and not (layer.get("head1x1") or {}).get("active")
        and layer["layer1x1"]["active"] and layer["layer1x1"].get("groups", 1) == 1
        and layer.get("groups_input", 1) == layer.get("groups_input_mixin", 1) == 1
        and not any((v or {}).get("active") for k, v in layer.items() if k.endswith("_film"))
        and head["kernel_size"] == 16 and head.get("head_dilation", 1) == 1
        and head["out_channels"] == 1 and head["bias"]
        and len(model["weights"]) == (1871 if c == 3 else 12146)
        and all(type(v) in (float, int) and math.isfinite(v) and abs(v) <= 3.4e38
                for v in model["weights"])
        and abs(model["weights"][-1]) >= 1e-12
    ):
        raise ValueError("Expected standard A2 Lite or Full, mono at 48 kHz.")
    return c


class Net(nn.Module):
    """Inputs have shape (batch, 1, frames), including HISTORY frames of context."""

    def __init__(self, model):
        super().__init__()
        c = validate(model)
        weights = torch.tensor(model["weights"], dtype=torch.float32)
        offset = 0

        def take(*shape):
            nonlocal offset
            offset += math.prod(shape)
            return nn.Parameter(weights[offset - math.prod(shape):offset].view(*shape))

        self.first = take(1, c, 1)
        self.layers = nn.ModuleList([
            nn.ParameterList([take(c, c, k), take(c), take(1, c, 1), take(c, c, 1), take(c)])
            for k in KERNELS
        ])
        self.head = nn.ParameterList([take(1, c, 16), take(1), take(1)])
        self.head[-1].requires_grad_(False)
        assert offset == len(weights)

    def features(self, x):
        h = self.first * x
        acc = 0
        length = x.size(-1) - HISTORY + 15
        for i, (d, (conv, bias, skip, mix, base)) in enumerate(zip(DILATIONS, self.layers)):
            z = F.conv1d(h, conv, bias, dilation=d)
            a = F.leaky_relu(z + skip * x[..., -z.size(-1):], 0.01)
            acc = acc + a[..., -length:]
            if i != len(KERNELS) - 1:
                h = h[..., -a.size(-1):] + F.conv1d(a, mix, base)
        return acc

    def forward(self, x):
        filt, bias, scale = self.head
        return F.conv1d(self.features(x), filt, bias) * scale

    def weights(self):
        return torch.cat([w.detach().flatten() for w in self.parameters()]).tolist()


@torch.no_grad()
def render(net, samples):
    """Render one continuous recording, starting from the settled silent state."""
    padded = F.pad(samples, (HISTORY, 0))
    block = 48000
    return torch.cat([net(padded[i:i + block + HISTORY].view(1, 1, -1)).flatten()
                      for i in range(0, len(samples), block)])
