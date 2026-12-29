import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font=font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc')
a=np.load('A2_73.npz');b=np.load('A4_73.npz')
fig,axes=plt.subplots(2,4,figsize=(12,7),layout='constrained')
v=np.percentile(abs(a['x']),99)
for i,(title,z) in enumerate(zip(['观测波形','目标波形','A2 补偿','A4 补偿','初始 Q = 55','真实 Q','A2 反演 Q','A4 反演 Q'],[a['y'],a['x'],a['pred'],b['pred'],a['q']*0+55,a['q'],a['qp'],b['qp']])):
    ax=axes.flat[i]
    im=ax.imshow(z,aspect='auto',extent=[1,128,1.02,0],**(dict(cmap='RdBu_r',vmin=-v,vmax=v) if i<4 else dict(cmap='viridis',vmin=20,vmax=150)))
    ax.set_title(title,fontproperties=font,fontsize=13)
    if i%4==0:ax.set_ylabel('时间 (s)',fontproperties=font)
    if i>3:ax.set_xlabel('道号',fontproperties=font)
    if i%4==3:fig.colorbar(im,ax=axes[i//4,:],shrink=.8)
fig.suptitle('气烟囱合成剖面   /   T1c 第一张   /   随机种子 73',fontproperties=font,fontsize=16)
fig.savefig('example.png',dpi=150)
