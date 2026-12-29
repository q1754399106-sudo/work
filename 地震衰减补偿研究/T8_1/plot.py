from train import ROOT, init, section, operator, DT
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

torch.set_num_threads(2)
plt.rcParams['font.family']='Microsoft YaHei'
fig,axs=plt.subplots(2,5,figsize=(12,6),layout='constrained',sharey=True)
with torch.no_grad():
    for ax,db,q in zip(axs,[10,30],[40,50]):
        y,p,c,target,faults=section(5000,50,db)
        A,step=operator(q)
        x=y
        for _ in range(6):
            x=x-step*(A.T@(A@x-y))
        values=[target,y,x]
        for mode in ['tuned','full']:
            net=init(mode)
            net.load_state_dict(torch.load(ROOT/(mode+'.pt'),weights_only=True))
            values.append(net.eval()(y,p,c,A,step,q,DT))
        for panel,v,label in zip(ax,values,['参考','含噪输入','物理迭代 6 步','同条件微调 T8','T8.1']):
            limit=float(target.abs().max())
            panel.imshow(v,aspect='auto',cmap='seismic',vmin=-limit,vmax=limit,extent=(.5,32.5,255,-1))
            for f in faults:
                panel.axvline(f+.5,color='black',ls=':',lw=.7)
            panel.set_title(label)
            panel.set_xlabel('道号')
        ax[0].set_ylabel(f'加噪 {db} dB，估计 Q={q}\n时间 (ms)')
fig.suptitle('双断层合成剖面  ·  真实 Q=50  ·  样本 5000  ·  每行共用振幅色标')
fig.savefig(ROOT/'comparison.png',dpi=125)
