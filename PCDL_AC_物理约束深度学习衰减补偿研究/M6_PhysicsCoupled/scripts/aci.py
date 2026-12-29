from train import *
from baselines_jointq import aci_2d_varq_unsupervised
from metrics_jointq import compute_snr_mse
root=Path(sys.argv[1]);stage=sys.argv[2]
data=np.load(root/(stage+'.npz'))
ids=list(range(0,len(data['D_obs']),len(data['D_obs'])//4)) if stage=='pilot' else range(len(data['D_obs']))
y=data['D_obs'][ids];d=data['D_sta'][ids]
with t.no_grad():
    for arch in ['M2','M4']:
        for seed in cfg[stage]:
            net=Net(arch,'base').to(dev).eval()
            net.load_state_dict(t.load(f'checkpoints/{stage}_{arch}_base_{seed}.pt',weights_only=True))
            pred=t.cat([net(features(a.to(dev)))['beta_hat'].cpu() for a in t.from_numpy(y).split(4)]).numpy()
            for i,idx in enumerate(ids):
                st=time.perf_counter()
                z,diag=aci_2d_varq_unsupervised(y[i],100/pred[i])
                print(json.dumps(dict(arch=arch,seed=seed,index=idx,snr=compute_snr_mse(z,d[i])[0],seconds=time.perf_counter()-st,**diag)),flush=True)
