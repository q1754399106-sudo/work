from pathlib import Path
import csv,json,sys,math
import numpy as np
from scipy.stats import norm
cfg=json.load(open('config/frozen.json'))
R=Path('results')
def read(p):
    with open(p) as f:return list(csv.DictReader(f))
def export(p,rows):
    with open(R/p,'w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
def tail(a):
    n=math.ceil(a.shape[-1]*.1)
    return np.partition(a,n-1,axis=-1)[...,:n].mean(-1)
def stats(stage):
    keys=['snr_full','beta_rmse','phase','noise','physics','q_mape_pct','tstar_rmse_ms','rel','SSIM','hf_rel','abs_lag_ms_p95','deep_oob_ratio','ms','change']
    table={};rows=[];order=None;sub=[]
    for path in sorted(R.glob(stage+'_*_'+stage+'.csv')):
        _,arch,arm,seed,_=path.stem.split('_')
        name=arch+'_'+arm
        data=read(path)
        ids=[(r['regime'],r['parent']) for r in data]
        if order is None:order=ids
        assert order==ids and len(set(x[1] for x in ids))==len(ids)
        a=np.array([[float(r[k]) for k in keys] for r in data])
        assert np.isfinite(a).all()
        table.setdefault(name,[]).append(a)
    for name in table:
        assert len(table[name])==len(cfg[stage])
        a=table[name]=np.stack(table[name])
        logs=[json.load(open(R/f'{stage}_{name}_{s}.json')) for s in cfg[stage]]
        h=[r for log in logs for r in log['history']]
        rows.append(dict(model=name,**dict(zip(keys,a.mean((0,1)))),tail=tail(a[:,:,0]).mean(),params=logs[0]['params'],MB=max(l['peak_MB'] for l in logs),epoch_s=np.mean([r['seconds'] for r in h]),total_s=sum(r['seconds'] for r in h),cos=np.mean([r['cos'] for r in h]),neg=np.mean([r['cos']<0 for r in h]),worst=order[a[:,:,0].mean(0).argmin()][1]))
        for g in sorted(set(i[0] for i in order)):
            sub.append(dict(model=name,group=g,**dict(zip(keys,a[:,[i for i,r in enumerate(order) if r[0]==g]].mean((0,1))))))
    export(stage+'_summary.csv',rows);export(stage+'_regimes.csv',sub)
    groups=[np.where(np.array(order)[:,0]==g)[0] for g in sorted(set(i[0] for i in order))]
    rng=np.random.default_rng(62008)
    idx=np.column_stack([rng.choice(g,(10000,len(g))) for g in groups])
    contrasts=[];needed=[];gate={}
    pairs=[(k,k.split('_')[0]+'_base') for k in table if not k.endswith('_base')]
    pairs+=[('M4_base','M2_base'),('M4_full','M2_base'),('M4_full','M2_full'),('M5-G_base','M5-L_base'),('interaction','zero')]
    for l,r in pairs:
        if l=='interaction':
            A=table['M4_full']-table['M4_base'];B=table['M2_full']-table['M2_base']
        elif l not in table or r not in table:continue
        else:A,B=table[l],table[r]
        D=A-B;single=D.mean(1)
        wins=int(((single[:,0]>0)&(single[:,1]<0)).sum())
        d=D.mean(0)[:,:5]
        out=dict(left=l,right=r,wins=wins)
        bs=np.concatenate([d[u].mean(1) for u in np.array_split(idx,100)])
        for i,k in enumerate(keys[:5]):
            out[k]=d[:,i].mean()
            out[k+'_lo'],out[k+'_hi']=np.quantile(bs[:,i],[.025,.975])
        if l!='interaction':
            out['tail']=np.mean(tail(A[:,:,0])-tail(B[:,:,0]))
            boots=np.concatenate([(tail(A[:,u,0])-tail(B[:,u,0])).mean(0) for u in np.array_split(idx,100)])
            out['tail_lo'],out['tail_hi']=np.quantile(boots,[.025,.975])
        else:out.update(tail='',tail_lo='',tail_hi='')
        contrasts.append(out)
        if l in ('M2_full','M4_full') and r in ('M2_base','M4_base','M2_full'):
            for i,target in enumerate(cfg['targets']):
                sd=np.sqrt(np.mean([np.var(d[g,i],ddof=1) for g in groups]))
                needed.append(dict(left=l,right=r,metric=keys[i],sd=sd,n=math.ceil(((norm.ppf(.975)+norm.ppf(.9))*sd/target)**2)))
            if l[:2]==r[:2]:gate[l]=bool(wins>=2 and out['snr_full']>0 and out['beta_rmse']<0)
            if stage=='confirm' and l=='M4_full' and r.startswith('M2'):
                gate[r]=bool(wins>=4 and out['snr_full_lo']>0 and out['beta_rmse_hi']<0 and out['phase_hi']<=2 and out['noise_hi']<=.1 and out['tail_lo']>=-.2)
    export(stage+'_paired.csv',contrasts);export(stage+'_power.csv',needed)
    gate['per_regime']=max(120,6*math.ceil(max(i['n'] for i in needed)/24))
    (R/(stage+'_gate.json')).write_text(json.dumps(gate,indent=1))
    print(stage,gate)
if __name__=='__main__':stats(sys.argv[1])
