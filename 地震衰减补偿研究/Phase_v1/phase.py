from pathlib import Path
import numpy as np, csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent
data=root.parent/'Section_v1'
d=np.load(data/'control/section.npz')
dt=float(d['dt_s']);q=float(d['q']);t=d['time_s'];fr=.5/dt
N=1024;f=np.fft.rfftfreq(N,dt);p=(f/fr)**(1/(np.pi*q))
mag=np.exp(-np.pi*t[:,None]*(f*p)/q)
phi=2*np.pi*t[:,None]*(f*(p-1))
carrier=np.exp(2j*np.pi*t[:,None]*f)
def op(phase):
    return np.fft.irfft(np.conj(mag*carrier*np.exp(1j*phase)),n=N,axis=1)[:,:len(t)]
full=op(phi);amp=op(0)
for case in ['control','marmousi']:
    a=np.load(data/case/'section.npz')
    rel=lambda m:np.linalg.norm(m@a['reference']-a['attenuated'])/np.linalg.norm(a['attenuated'])
    print(case,'relative error full vs amplitude-only',rel(full),rel(amp))
    assert rel(full)<1e-10
j=240;fm=30.
traces=[d['reference'][:,j],amp@d['reference'][:,j],d['attenuated'][:,j],np.load(root.parent/'A6_v1'/'control_A6.1_0.npy')[:,j]]
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#cbd5e1','text.color':'#132e41','font.size':10})
fig,axs=plt.subplots(1,3,figsize=(13,4.7))
fig.subplots_adjust(left=.063,right=.98,bottom=.23,top=.73,wspace=.22)
fig.text(.035,.905,'衰减后的波峰向晚时移动，深部更明显',fontsize=17,weight='bold')
fig.text(.035,.806,'可控剖面  ·  3.00 km 处第 241 道  ·  各窗口按各自峰值归一化，仅比较时间和波形  ·  采样间隔 2 ms',fontsize=10.5)
def peak(u,v):
    k=np.argmax(v); a,b,c=v[k-1:k+2]
    return u[k]+.5*(a-c)/(a-2*b)*dt*1000
rows=[]
for ax,i in zip(axs,[0,7,12]):
    t0=d['horizon_s'][i,j];mask=(t>=t0-.029)&(t<=t0+.035)
    u=t[mask]*1000;peaks=[];phases=[]
    for z,color,style,name in zip(traces,['#183659','#939daa','#d14a23','#087965'],['-','--','-','-.'],['未衰减参考','只保留振幅衰减','完整衰减（无噪）','A6.1 补偿（含噪输入）']):
        v=z[mask]
        peaks.append(peak(u,v))
        phases.append(np.sum(v*np.exp(-2j*np.pi*fm*u/1000)))
        ax.plot(u,v/v.max(),style,color=color,lw=2,label=name)
    lag=np.subtract(peaks,peaks[0])
    dp=np.angle(np.array(phases)/phases[0],deg=True)
    theory=360*fm*t0*((fm/fr)**(1/(np.pi*q))-1)
    print(i+1,'lag',lag,'local phases',dp,'kernel',theory)
    rows.append([i+1,t0,*peaks,*lag[1:],*dp[1:],theory])
    ax.set_title(f'第 {i+1} 层   /   无噪峰值推迟 {lag[2]:.1f} ms',loc='left',fontsize=11.5)
    ax.set(xlabel='时间 (ms)',ylim=(-.8,1.15))
    ax.axhline(0,color='#adc0cf',lw=.7,zorder=-1)
    ax.grid(axis='y',alpha=.18);ax.tick_params(length=0)
axs[0].set_ylabel('归一化振幅')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
for n,r in [('phase',180),('preview',78)]:fig.savefig(root/(n+'.png'),dpi=r)
with open(root/'phase.csv','w',newline='') as h:
    w=csv.writer(h);w.writerow('event,t0_s,ref_peak_ms,amp_peak_ms,full_peak_ms,A61_peak_ms,amp_shift_ms,full_shift_ms,A61_shift_ms,amp_30Hz_deg,full_30Hz_deg,A61_30Hz_deg,kernel_30Hz_deg'.split(','));w.writerows(rows)
