from analyze import *
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
colors=['#354967','#b46122','#963d6d','#087e79']
fig,ax=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
for a,g in zip(ax[0],['control','marmousi']):
    a.axhline(50,color='gray',ls='--')
    for m,c in zip(models,colors):
        a.plot([27,30,33],[get(g,m,f,'Q')[0] for f in [27,30,33]],'o-',color=c)
    a.set_xticks([27,30,33]);a.set_ylim(30,73);a.set_xlabel('Assumed frequency for Q fit (Hz)');a.set_ylabel('Estimated Q')
    a.set_title('Control' if g=='control' else 'Marmousi2',loc='left')
for a,k,label in zip(ax[1],['mae','SNR'],['Q mean absolute error','Compensated SNR (dB)']):
    for i,(m,c) in enumerate(zip(models,colors)):
        a.bar(np.arange(3)+(i-1.5)*.19,[get(g,m,30,k).mean() for g in 'QNW'],width=.177,color=c)
    a.set_xticks(range(3),['Q sweep','Noise','Wavelet'])
    a.set_title(label+' at 30 Hz',loc='left')
for a in ax.flat:
    a.spines[['top','right']].set_visible(False);a.grid(axis='y',alpha=.17);a.set_axisbelow(True)
fig.legend([Line2D([0],[0],color=c,lw=4) for c in colors],['Independent','Depth variance','Full covariance','Stationary lag'],loc='outside upper center',ncol=4,frameon=False)
fig.savefig(p/'comparison.png',dpi=155)
