import csv,numpy as np,json
from pathlib import Path
R=Path('results')
def read(n):
    with open(R/(n+'.csv')) as f:return list(csv.DictReader(f))
def write(n,rows):
    with open(R/(n+'.csv'),'w',newline='') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def tail(v):return np.sort(v,axis=-1)[...,:3].mean(-1)
seeds=['61001','61002','61003']
data=sum([read(k) for k in seeds],[])
assert len(data)==3456 and len(set((a['seed'],a['parent'],a['model'],a['arm']) for a in data))==3456
rng=np.random.default_rng(61228002)
means=[];stats=[];G={}
for start in [0,32,64,96]:
    ix=np.column_stack([rng.choice(g,(10000,6)) for g in np.arange(24).reshape(4,6)])
    for name in ['E','F52']:
        def val(k):
            r=[a for a in data if a['start']==str(start) and a['model']==name and a['arm']==k]
            assert [int(a['parent']) for a in r]==list(range(start//32*24,start//32*24+24))*3
            A=np.array([[float(a[j]) for j in ['snr','phase','noise','beta','prefix_ms','change','deep']] for a in r]).reshape(3,24,7)
            assert np.isfinite(A).all()
            return A
        orig=val('raw')
        for k in ['raw','constant','first','equiv','history','outside']:
            A=val(k);assert np.array_equal(orig[:,:,3:5],A[:,:,3:5])
            means.append(dict(model=name,ms=start*4,arm=k,**dict(zip(['snr','phase','noise','beta','prefix_ms','change','deep'],A.mean((0,1)))),tail=tail(A[:,:,0]).mean()))
            if k=='raw':continue
            for ref in (['raw','constant','first'] if k=='equiv' else ['raw']):
                B=val(ref);D=A-B
                r=dict(model=name,ms=start*4,arm=k,ref=ref)
                for j,m in enumerate(['snr','phase','noise','tail']):
                    if j<3:
                        seedmeans=D[:,:,j].mean(1)
                        boots=D[:,:,j].mean(0)[ix].mean(1)
                    else:
                        seedmeans=tail(A[:,:,0])-tail(B[:,:,0])
                        boots=(tail(A[:,ix,0])-tail(B[:,ix,0])).mean(0)
                    r[m]=seedmeans.mean();r[m+'_lo'],r[m+'_hi']=np.quantile(boots,[.025,.975])
                    if j==0:r.update(wins=int((seedmeans>0).sum()),s1=seedmeans[0],s2=seedmeans[1],s3=seedmeans[2])
                stats.append(r)
                if k=='equiv' and name=='E':G[start,ref]=r
write('means',means);write('paired',stats)
H=G[64,'raw']
g=dict(standard=G[0,'raw']['snr']>=-.05,gain=H['snr']>=.2,lower=H['snr_lo']>0,seeds=H['wins']>=2,constant=G[64,'constant']['snr']>0,phase=H['phase_hi']<=2,noise=H['noise_hi']<=.1,tail=H['tail_lo']>=-.2)
g={k:bool(v) for k,v in g.items()};g['proceed']=all(g.values())
(R/'gate.json').write_text(json.dumps(g,indent=2));print(g)
for file in ['field','timing']:
    rows=read(file);out=[]
    for name,k in sorted({(a['model'],a.get('arm','')) for a in rows}):
        vals=[a for a in rows if a['model']==name and a.get('arm','')==k]
        fn=np.mean if file=='field' else np.median
        out.append(dict(model=name,arm=k,**{j:fn([float(a[j]) for a in vals]) for j in vals[0] if j not in ('seed','model','arm')}))
    write(file+'_summary',out)
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':['Arial','Microsoft YaHei'],'axes.unicode_minus':False,'pdf.fonttype':42})
fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained',sharey=True)
for ax,name in zip(axs,['E','F52']):
    for j,(k,col,lab) in enumerate(zip(['constant','first','equiv'],['#8a919d','#176d90','#c04a27'],['常 Q','首点外推','等效前史'])):
        r=[a for a in stats if a['model']==name and a['arm']==k and a['ref']=='raw']
        v=np.array([[a[m] for a in r] for m in ['snr','snr_lo','snr_hi']])
        ax.errorbar(np.arange(4)+.16*(j-1),v[0],yerr=[v[0]-v[1],v[2]-v[0]],fmt='o',capsize=3,color=col,label=lab)
    ax.set_xticks(range(4),['0','128','256','384']);ax.axhline(0,color='black',lw=.7);ax.axhline(.2,color='gray',ls='--',lw=.7)
    ax.set_title(name);ax.set_xlabel('窗口起点 (ms)');ax.legend(ncol=3,fontsize=8)
axs[0].set_ylabel('相对冻结原输出的 SNR 差 (dB)')
for ext in ['png','pdf']:fig.savefig('figures/deltas.'+ext,dpi=200)
