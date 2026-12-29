import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from run import DT, ROOT, T8, WaveMamba, operator, sample

torch.set_num_threads(2)
plt.rcParams["font.family"] = ["Microsoft YaHei"]
net, old = T8(), WaveMamba()
for model, folder in [(net, ROOT), (old, ROOT.parent/"T7_WaveMamba")]:
    model.load_state_dict(torch.load(folder/"weights.pt", weights_only=True))
    model.eval()
with torch.no_grad():
    A, step = operator(40)
    y, p, c, target, fault = sample(1000, A)
    x = y
    for _ in range(6):
        x = x - step*(A.T @ (A @ x-y))
    data = [target, y, old(y,p,c,A,step)[0], x, net(y,p,c,A,step,40,DT)]
    fig, axes = plt.subplots(1,5,figsize=(11,4), sharey=True, layout="constrained")
    limit = float(target.abs().max())
    for ax, z, name in zip(axes,data,['参考剖面','衰减输入','T7','物理迭代 6 步','T8']):
        ax.imshow(z, cmap='seismic', aspect='auto', interpolation='nearest',
                  vmin=-limit, vmax=limit, extent=(.5,32.5,255,-1))
        ax.axvline(fault+.5, color='#555555', ls=':', lw=.9)
        ax.set_title(name)
        ax.set_xlabel('道号')
    axes[0].set_ylabel('时间 (ms)')
    fig.suptitle('合成剖面对比   /   Q = 40   ·   样本 1000   ·   同一振幅色标，虚线为断层位置')
    fig.savefig(ROOT/'comparison.png', dpi=130)
