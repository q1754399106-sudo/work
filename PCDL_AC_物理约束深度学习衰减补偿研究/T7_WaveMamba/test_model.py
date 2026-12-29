"""CPU smoke test. One section per step, axes [time, trace]."""
import sys
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "T6_Parallel" / "scripts"))
from temporal import Temporal
from models import warp_feat_along_dip
from physics_ops import build_attenuation_matrix, estimate_structure_tensor_dip


def haar(x):
    # Undecimated Haar pyramid, details and final approximation sum to x.
    bands = []
    for lag in (1, 2, 4):
        low = (x + F.pad(x, (0, 0, lag, 0), mode="replicate")[:, :, :-lag]) / 2
        bands.append(x - low)
        x = low
    return bands + [x]


class WaveMamba(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(1, 3, (5, 1), padding=(2, 0))
        self.scales = nn.ModuleList(nn.Conv2d(3, 3, (k, 1), padding=(k//2, 0))
                                    for k in (3, 7, 13))
        self.mamba = Temporal("Bi")
        self.filters = nn.ModuleList(nn.Conv2d(3, 16, (5, 1), padding=(2, 0))
                                     for _ in range(4))
        self.band_gate = nn.Conv2d(64, 4, 1)
        self.fusion = nn.Conv2d(32, 16, 1)
        self.fault_gate = nn.Conv2d(17, 1, 1)
        self.head = nn.Sequential(nn.Conv2d(16, 16, (7, 1), padding=(3, 0)),
                                  nn.SiLU(), nn.Conv2d(16, 1, (5, 1), padding=(2, 0)))

    def forward(self, y, slope, coherence, A, step):
        x = self.stem(y[None, None])
        t = self.mamba(x + sum(F.silu(layer(x)) for layer in self.scales))
        bands = [F.silu(layer(b)) for layer, b in zip(self.filters, haar(x))]
        weights = self.band_gate(torch.cat(bands, 1)).softmax(1)
        w = sum(b * a for b, a in zip(bands, weights.split(1, 1)))
        alpha = self.fusion(torch.cat([t, w], 1)).sigmoid()
        z = alpha*t + (1-alpha)*w
        correction = 0
        for dx in (-1, 1):
            diff = warp_feat_along_dip(z[0], slope, dx)[None] - z
            c = coherence[None, None]
            gate = self.fault_gate(torch.cat([diff.abs(), c], 1)).sigmoid()
            correction = correction + 0.5 * c * gate * diff
        raw = y + self.head(z + correction)[0, 0]
        return raw - step * (A.T @ (A @ raw - y)), raw


def sample(seed, A):
    rng = np.random.default_rng(seed)
    t, x = np.mgrid[:len(A), :32]
    fault = rng.integers(10, 23)
    shift = (x >= fault)*rng.integers(5, 13) + rng.uniform(-.45, .45)*(x-16)
    clean = np.zeros_like(t, dtype=float)
    for center in range(20, len(A)-15, 16):
        delay = t-center-shift-rng.uniform(-4, 4)-3*np.sin(x/8+rng.uniform(0, 6))
        u = (np.pi*.002*rng.uniform(22, 45)*delay)**2
        clean += rng.normal()*(1-2*u)*np.exp(-u)
    truth = torch.tensor(clean, dtype=torch.float32)
    obs = A @ truth
    obs += obs.square().mean().sqrt()*10**(-30/20)*torch.tensor(rng.normal(size=t.shape)).float()
    scale = obs.std()
    y = obs/scale
    p, c = estimate_structure_tensor_dip(y.numpy(), (2, 1), (4, 2))
    return y, torch.Tensor(p), torch.Tensor(c), truth/scale, fault


def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    A = torch.Tensor(build_attenuation_matrix(128, .002, 40.))
    step = 1 / torch.linalg.matrix_norm(A, 2).square()
    model = WaveMamba()
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    test = [sample(i, A) for i in range(1000, 1012)]
    v = test[0][0][None, None]
    torch.testing.assert_close(sum(haar(v)), v)

    @torch.no_grad()
    def evaluate():
        rows = []
        for y, p, c, target, fault in test:
            pred, raw = model(y, p, c, A, step)
            assert pred.shape == y.shape and torch.isfinite(pred).all()
            residual = lambda a: (A @ a - y).norm()
            assert residual(pred) <= residual(raw) + 1e-5
            mask = slice(fault-2, fault+2)
            def snr(a, region=slice(None)):
                return float(20*torch.log10(target[:, region].norm() /
                                            (target-a)[:, region].norm()))
            rows.append([snr(y), snr(raw), snr(pred), snr(y, mask), snr(pred, mask),
                         float(residual(pred)/residual(raw))])
        keys = ["input_db", "raw_db", "output_db", "fault_input_db",
                "fault_output_db", "residual_ratio"]
        return dict(zip(keys, np.mean(rows, axis=0).tolist()))

    results = {"initial": evaluate()}
    for i in range(200):
        y, p, c, target, _ = sample(i, A)
        opt.zero_grad()
        pred, _ = model(y, p, c, A, step)
        loss = F.mse_loss(pred, target)
        loss.backward()
        if i == 0:
            assert all(a.grad is not None and a.grad.abs().sum() > 0 for a in model.parameters())
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
    results["trained"] = evaluate()
    torch.save(model.state_dict(), ROOT / "weights.pt")
    report = json.dumps(results, indent=2)
    (ROOT / "results.json").write_text(report)
    print(report)


if __name__ == "__main__":
    main()
