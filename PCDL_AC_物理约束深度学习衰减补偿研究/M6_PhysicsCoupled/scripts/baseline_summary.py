from eval import *
@t.no_grad()
def summarize():
    rows=[]
    data=np.load('data/dev.npz')
    y,d,b=[t.from_numpy(data[k]) for k in ('D_obs','D_sta','beta_true')]
    aci=[json.loads(r) for r in open('results/dev_aci.jsonl')]
    assert len(aci)==1440
    x=t.cat([features(a) for a in y.split(8)])
    for arch in ('M2','M4'):
        for seed in cfg['dev']:
            net=Net(arch,'base').eval()
            net.load_state_dict(t.load(f'checkpoints/dev_{arch}_base_{seed}.pt',map_location='cpu',weights_only=True))
            z=[net(a) for a in x.split(4)]
            err=t.cat([r['d_hat'] for r in z])-d
            be=t.cat([r['beta_hat'] for r in z])-b
            snr=20*(d.flatten(1).norm(dim=1)/err.flatten(1).norm(dim=1)).log10()
            r=[a for a in aci if a['arch']==arch and a['seed']==seed]
            assert [a['index'] for a in r]==list(range(240))
            row=dict(model=arch,seed=seed,snr=float(snr.mean()),beta=float(be.square().mean((1,2)).sqrt().mean()),aci=np.mean([a['snr'] for a in r]))
            rows.append(row);print(row,flush=True)
    save(Path('results/baselines_dev.csv'),rows)
if __name__=='__main__':summarize()
