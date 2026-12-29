from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).parent
d=np.load(root/'example.npz')
plt.rcParams['font.family']='Microsoft YaHei'
fig,axes=plt.subplots(1,5,figsize=(12,5),sharey=True,layout='constrained')
v=np.percentile(abs(d['target']),99.7)
for ax,key,title in zip(axes,['target','input','phys30','tuned','full'],['参考','衰减输入','物理迭代 30 步','微调 T8','T8.1']):
    ax.imshow(d[key],aspect='auto',cmap='seismic',vmin=-v,vmax=v,extent=(570,618,512,0))
    ax.set_title(title)
    ax.set_xlabel('模型道号')
axes[0].set_ylabel('窗口相对时间 (ms)')
fig.suptitle('Marmousi2   |   15 dB 彩色噪声   |   真实 Q 从 70 降至 30，反演 Q = 50   |   统一色标')
fig.savefig(root/'comparison.png',dpi=140)
