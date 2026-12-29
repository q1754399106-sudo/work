"""Single-section inversion, [time, trace], constant Q, shared stage weights."""
from pathlib import Path
import sys
import math
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "T7_WaveMamba"))
from test_model import WaveMamba, haar, warp_feat_along_dip, sample, build_attenuation_matrix


def power(x):
    return F.avg_pool2d(x.square(), (9, 3), 1, (4, 1), count_include_pad=False)


def priors(y, q, dt):
    # Approximate band centers for the three Haar details and approximation.
    t = torch.arange(y.size(0), device=y.device, dtype=y.dtype) * dt
    f = y.new_tensor([.375, .1875, .09375, .03125]) / dt
    loss = -torch.expm1(-math.pi*f[:, None, None]*t[None, :, None]/q)
    bands = torch.cat(haar(y[None, None]), 1)
    # White noise estimate from finest detail MAD, corrected for filter energy.
    sigma2 = 2 * (bands[:, 0].abs().median() / .67449).square()
    noise = sigma2 * y.new_tensor([.5, .25, .125, .125])[None, :, None, None]
    reliability = (1 - noise/(power(bands)+1e-7)).clamp(0, 1)
    return loss[None].expand_as(bands), reliability


class T8(WaveMamba):
    def __init__(self, stages=3, predictor=True):
        super().__init__()
        self.stem = nn.Conv2d(3, 3, (5, 1), padding=(2, 0))
        self.band_gate = nn.Conv2d(76, 4, 1)
        self.fault_gate = nn.Conv2d(19, 1, 1)
        self.predictor = predictor
        self.steps = nn.Parameter(torch.full((stages,), 1.5))

    def forward(self, y, p, c, A, step, q, dt, mode="full", diagnostics=None):
        loss, reliable = priors(y, q, dt)
        if mode == "no_prior":
            loss = torch.zeros_like(loss)
        edges = []
        for dx in (-1, 1):
            yn, pn = warp_feat_along_dip(torch.stack([y, p]), p, dx)
            error = power((yn-y)[None, None]) / (power(y[None, None])+power(yn[None, None])+1e-6)
            edges.append((dx, torch.cat([c[None, None], (pn-p).abs()[None, None], error], 1)))
        x = y
        for logit in self.steps:
            grad = A.T @ (A @ x - y)
            h = self.stem(torch.stack([x, y, grad])[None])
            time = self.mamba(h + sum(F.silu(layer(h)) for layer in self.scales))
            b = [F.silu(layer(v)) for layer, v in zip(self.filters, haar(h))]
            feedback = torch.cat(haar(grad[None, None]), 1).abs()
            logits = self.band_gate(torch.cat(b + [loss, reliable, feedback], 1))
            weights = (logits + loss*reliable + torch.log(.1+reliable)).softmax(1)
            freq = sum(v*a for v, a in zip(b, weights.split(1, 1)))
            alpha = self.fusion(torch.cat([time, freq], 1)).sigmoid()
            z = alpha*time + (1-alpha)*freq
            delta = 0
            for dx, edge in edges:
                diff = warp_feat_along_dip(z[0], p, dx)[None] - z
                gate = self.fault_gate(torch.cat([diff.abs(), edge], 1)).sigmoid()
                gate = gate * edge[:, :1] * torch.exp(-edge[:, 1:2]-2*edge[:, 2:])
                if mode == "open_gate":
                    gate = torch.ones_like(gate)
                delta = delta + .5 * gate * diff
            base = x - step*grad if self.predictor else x
            raw = base + self.head(z+delta)[0, 0]
            r = A @ raw - y
            x = raw - step * (1.5*logit.sigmoid()) * (A.T @ r)
            if diagnostics is not None:
                diagnostics.append((r.norm().item(), (A @ x-y).norm().item()))
        return x

