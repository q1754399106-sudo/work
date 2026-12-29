from scalar import *
from network import Net
models=root.parent/'A5_tstar'
@t.no_grad()
def audit(case):
    ref,y,_=load(case)
    scale=y.square().mean().sqrt().item()
    y=(y/scale).float()
    ref=(ref/scale).float()
    rows=[]
    for kind in ['A2','A4','A5']:
        for seed in [73,74,75]:
            net=Net(kind).to(dev)
            net.load_state_dict(t.load(models/f'{kind}_{seed}.pt',weights_only=True,map_location=dev))
            net.eval()
            pieces=[]
            for j in range(0,481,24):
                start=max(0,j-4);s=slice(j-start,j-start+24)
                net(y[None,:,start:j+28],False,.002,55)
                pieces.append(t.stack(net.audit)[:,: ,0,:,s])
            stages=t.cat(pieces,-1)
            saved=t.tensor(np.load(models/'v1'/f'{case}_{kind}_{seed}_free_Q.npy'),device=dev)
            for k,(x,b,gb,phys,learned,r) in enumerate(stages):
                final=100/(b+phys+learned).clamp(.5,10)
                diff=float((final-saved[k]).abs().max())
                assert diff<.01,diff
                q=100/b
                qp=100/(b+phys).clamp(.5,10)
                ql=100/(b+learned).clamp(.5,10)
                rms=lambda v:float(v.square().mean().sqrt())
                rows.append(dict(case=case,kind=kind,seed=seed,k=k+1,pre_Q=float(q.mean()),X_snr=snr(x,ref),
                     residual=rms(r),grad_beta=float(gb.sum()/y.square().sum()),phys_db=float(phys.mean()),
                     learned_db=float(learned.mean()),Q_phys_only=float(qp.mean()),Q_prior_only=float(ql.mean()),
                     Q_actual=float(final.mean()),phys_Q_RMSE=rms(qp-50),prior_Q_RMSE=rms(ql-50),actual_Q_RMSE=rms(final-50),
                     prior_dot_grad=float((learned*gb).sum()/y.square().sum()),replay_max_diff=diff))
            print(case,kind,seed,rows[-3]['grad_beta'],rows[-3]['Q_phys_only'],rows[-3]['Q_prior_only'],diff)
    return rows
if __name__=='__main__':save('neural_audit.csv',audit('control')+audit('marmousi'))
