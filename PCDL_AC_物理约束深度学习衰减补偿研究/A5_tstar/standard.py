from run import *
import run
run.data=data=data.parent/'reference56'
import json
@t.no_grad()
def evaluate(kind,seed):
    model=Net(kind).cuda()
    model.load_state_dict(t.load(f'{kind}_{seed}.pt',weights_only=True))
    model.eval()
    rows=[]
    for split in ('standard120',):
        meta=json.loads((data/f'{split}_meta.json').read_text())
        mask=t.tensor(np.load(data/f'{split}.npz')['anom_mask']>0,device='cuda')
        for i,(y,x,b) in enumerate(load(split)):
            group=meta[i]['test_regime'][:3]
            if split=='extra' and group!='shadow':continue
            tiles=[model(v[None]) for v in y.split(32,-1)]
            z=t.cat([a[0][0] for a in tiles],-1)
            q=100/b
            if seed==73 and i in (0,30,60,90):
                np.savez(f'std_{kind}_{i}.npz',x=x.cpu(),y=y.cpu(),q=q.cpu(),pred=z.cpu(),qp=(100/t.cat([a[1][0] for a in tiles],-1)).cpu())
            def rms(v):return v.square().mean().sqrt()
            for k in range(3):
                p=t.cat([a[2][k][1][0] for a in tiles],-1)
                u=100/p
                corr=F.cosine_similarity((q-q.mean()).flatten(),(u-u.mean()).flatten(),dim=0)
                metrics=[rms(u-q),rms(p-b),corr,1000*rms(wang.cumulative_tstar(u)-wang.cumulative_tstar(q))]
                if k==2:metrics.append(20*t.log10(rms(x)/rms(x-z)))
                row=[kind,seed,group,i,k+1]+[a.item() for a in metrics]
                if k!=2:row.append('')
                if group in ('shadow','T1c'):
                    m=mask[i] if group=='T1c' else q<40
                    row.extend([(v[~m].mean()-v[m].mean()).item() for v in [q,u]])
                    row.append((u[m]-q[m]).abs().mean().item())
                else:row.extend(['']*3)
                rows.append(row)
    with open(f'std_metrics_{kind}_{seed}.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['kind','seed','group','id','stage','Q_RMSE','beta_RMSE','corr','tstar_ms','SNR','contrast_true','contrast','core_MAE']);w.writerows(rows)
    print(kind,seed,len(rows))
if __name__=='__main__':
    for kind in sys.argv[1:] or ['A2','A4','A5']:
        for seed in [73,74,75]:evaluate(kind,seed)

