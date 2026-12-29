"""Recompute endpoints and intervals from per-section records, validate run completeness."""
from stats import *
import torch
from hashlib import sha256
def audit(stage,expected):
    sets={};ids=None
    seeds=cfg[stage]
    summary=read(R/f'{stage}_summary.csv')
    assert len(summary)==expected
    lines=['# '+stage+' 全指标及反例审计','','| '+' | '.join(summary[0])+' |','|'+'---|'*len(summary[0])]
    for row in summary:
        m=row['model'];sets[m]=[];cos=[]
        lines.append('| '+' | '.join(row.values())+' |')
        for seed in seeds:
            n=f'{stage}_{m}_{seed}'
            p=Path('checkpoints',n+'.pt')
            j=json.load(open(R/(n+'.json')))
            h=j['history']
            assert j['name']==n and len(h)==(22 if stage=='dev' else (34 if m.endswith('_budget') else 4))
            weights=torch.load(p,map_location='cpu',weights_only=True)
            assert all(torch.isfinite(x).all() for x in weights.values())
            assert np.isfinite([[e[k] for k in ['train','val','cos','gq','gw','seconds','physics']] for e in h]).all()
            cos.extend(e['cos'] for e in h)
            if m.endswith('_full'):
                steps=weights['steps'].sigmoid().numpy()
                assert len(steps)==3 and np.allclose(steps,min(h,key=lambda e:e['val'])['steps'])
                assert np.all((steps>0)&(steps<1)) and min(e['physics'] for e in h)>0
            raw=read(R/(n+'_'+stage+'.csv'))
            order=[r['parent'] for r in raw]
            if ids is None:ids=order
            assert ids==order and len(set(order))==(24 if stage=='pilot' else 240)
            sets[m].append([[float(r[k]) for k in ['snr_full','beta_rmse','physics','noise','phase']] for r in raw])
        a=sets[m]=np.asarray(sets[m])
        assert np.isfinite(a).all() and np.allclose(a.mean((0,1)),[float(row[k]) for k in ['snr_full','beta_rmse','physics','noise','phase']],rtol=1e-8)
        assert np.isclose(float(row['neg']),np.mean(np.array(cos)<0))
    ref=sets['M4_full'].mean((0,1))
    for k,label,sgn in [(0,'SNR',1),(1,'β RMSE',-1),(2,'物理残差',-1),(3,'噪声增益',-1),(4,'相位误差',-1)]:
        lines.append('\n反超主推 / 恶化项核查，'+label+' 优于 M4_full 的方法为 '+('、'.join(m for m,a in sets.items() if (a.mean((0,1))[k]-ref[k])*sgn>1e-10) or '无')+'。')
    paired=read(R/f'{stage}_paired.csv')
    rng=np.random.default_rng(62008)
    indices=np.column_stack([rng.choice(g,(10000,len(g))) for g in np.array_split(np.arange(len(ids)),4)])
    for r in paired:
        l,b=r['left'],r['right']
        D=sets[l]-sets[b] if l!='interaction' else (sets['M4_full']-sets['M4_base'])-(sets['M2_full']-sets['M2_base'])
        for i,k in enumerate(['snr_full','beta_rmse']):
            assert abs(D[:,:,i].mean()-float(r[k]))<1e-8
            vals=D[:,:,i].mean(0)[indices].mean(1)
            assert np.allclose(np.percentile(vals,[2.5,97.5]),[float(r[k+'_lo']),float(r[k+'_hi'])])
        a=D.mean(1);assert int(r['wins'])==sum((a[:,0]>0)&(a[:,1]<0))
    for f,keys in [('train.py',['self.net(x)','solve(o','forward_operator(o','model.weight*phys','gradprobe(model,o']),('wang.py',['t.expm1','t.polar','A.mT','B=bound','s.sigmoid()'])]:
        src=Path('scripts',f).read_text(encoding='utf8').splitlines()
        for key in keys:
            i=next(i for i,s in enumerate(src,1) if key in s)
            lines.append(f'\n- {f} L{i}  '+chr(96)+src[i-1].strip()+chr(96))
    Path('reports',stage+'_all_metrics.md').write_text('\n'.join(lines),encoding='utf8')
    print(stage,len(summary)*len(seeds),'runs checked, paired bootstrap and raw metrics match')
def check():
    assert json.load(open(R/'numerics.json'))['passed']
    audit('pilot',32)
    if 'pilot' in sys.argv:return
    audit('dev',4)
    assert len(open(R/'dev_aci.jsonl').readlines())==1440
    comp=read(R/'vs56.csv');assert len(comp)==8 and all(r['seeds']=='3' for r in comp)
    rows=read(R/'vs56_sections.csv');assert len(rows)==2016
    for c in comp:
        r=[a for a in rows if a['split']==c['split'] and ('_'+c['model']+'_') in a['name']]
        assert len(r)==(360 if c['split']=='standard' else 144)
        for k in ['snr','beta']:
            assert np.isclose(np.mean([float(a[k])-float(a['E_'+k]) for a in r]),float(c['d_'+k]))
    for p in ['transfer','confusion','interventions','latency','extraMeans','fieldMeans','regimes','power']:
        assert (R/f'dev_{p}.csv').stat().st_size>50
    assert len(list(Path('figures').glob('dev_*.png')))>=6
    assert len(list(Path('checkpoints').glob('*.pt')))==108
    print('PASS: integrity only, not an experimental win')
if __name__=='__main__':check()
