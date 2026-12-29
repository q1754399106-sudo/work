from run import *
@t.no_grad()
def evaluate():
    test=load('pilot')
    masks=t.tensor(np.load(data/'pilot.npz')['anom_mask']>0,device='cuda')
    with open('stages.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['kind','seed','id','stage','q_rmse','beta_rmse','spatial_corr_q','true_q_out_minus_in','pred_q_out_minus_in'])
        for kind in ['A2','A4']:
            for seed in [73,74,75]:
                model=Net(kind).cuda()
                model.load_state_dict(t.load(f'{kind}_{seed}.pt',weights_only=True))
                for i,(y,x,b) in enumerate(test):
                    q=100/b
                    tiles=[model(v[None])[2] for v in y.split(32,-1)]
                    mask=masks[i]
                    def contrast(z):
                        return (z[~mask].mean()-z[mask].mean()).item() if 12<=i<18 else ''
                    for k in range(3):
                        p=t.cat([a[k][1][0] for a in tiles],-1)
                        z=100/p
                        corr=F.cosine_similarity((q-q.mean()).flatten(),(z-z.mean()).flatten(),dim=0)
                        w.writerow([kind,seed,i,k+1,(z-q).square().mean().sqrt().item(),(p-b).square().mean().sqrt().item(),corr.item(),contrast(q),contrast(z)])
if __name__=='__main__':evaluate()
