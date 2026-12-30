from analyze import *
import matplotlib.pyplot as plt
s=read('sweep.csv')
fig,ax=plt.subplots(2,3,figsize=(13,7),layout='constrained',gridspec_kw={'height_ratios':[1.3,1]})
d=np.load(p.parent/'Section_v1/marmousi/section.npz')
v=np.percentile(abs(d['reference']),99.5)
for a,m,title in zip(ax[0],['reference','Full','AutoFull'],['Reference','Fixed covariance','Adaptive covariance']):
    z=d[m] if m=='reference' else np.load(p/'out'/f'marmousi_{m}.npy')
    a.imshow(z,cmap='seismic',vmin=-v,vmax=v,extent=[0,6,1,0],aspect='auto',interpolation='none')
    a.set_title(title);a.set_xlabel('Distance (km)')
ax[0,0].set_ylabel('Time (s)')
a,b,c=ax[1]
for i,(m,color,title) in enumerate(zip(['I','Full','AutoFull'],['#536a8c','#ba571c','#008876'],['Independent','Fixed','Adaptive'])):
    z=[r for r in s if r['model']==m]
    a.plot([r['true'] for r in z],[r['Q'] for r in z],color=color,marker='o',ls='--' if i==2 else '-',lw=1.5,ms=8-i*2)
    for axis,k in [(b,'mae'),(c,'SNR')]:
        axis.bar(np.arange(3)+(i-1)*.25,[vals(g,m,k).mean() for g in 'QNW'],width=.23,color=color,label=title)
        axis.set_xticks(range(3),['Q sweep','Noise','Wavelet'])
a.plot([25,110],[25,110],':',color='black');a.set_xlabel('True Q');a.set_title('Marmousi2 estimated Q')
b.set_title('Test set Q absolute error');c.set_title('Test set SNR (dB)')
for a in ax[1]:a.spines[['right','top']].set_visible(False)
fig.legend(*b.get_legend_handles_labels(),loc='outside lower center',ncol=3,frameon=False)
fig.savefig(p/'compare.png',dpi=160)
