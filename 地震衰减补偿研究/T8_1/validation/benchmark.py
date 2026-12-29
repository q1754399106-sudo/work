import csv
from train import ROOT, DT, init, torch, np, build_attenuation_matrix, estimate_structure_tensor_dip
from datasets import _build_marmousi2_reflectivity

@torch.no_grad()
def run():
    torch.set_num_threads(2)
    data = _build_marmousi2_reflectivity(330,576,320,DT,
        marmousi2_mat=ROOT.parents[1]/'M6_PhysicsCoupled/data/marmousi2_vp_12p5m_full.mat')[0]
    nets = {}
    for mode in ['tuned','no_shrink','no_band_q','full']:
        model = init(mode)
        folder = ROOT if mode.startswith('no_') else ROOT.parent
        model.load_state_dict(torch.load(folder/(mode+'.pt'),weights_only=True))
        nets[mode] = model.eval()
    A,V = [torch.Tensor(build_attenuation_matrix(256,DT,q)) for q in (50.,np.linspace(70.,30.,256))]
    rows=[]
    summary=[]
    for case,forward,inverse in [('constant',A,A),('known',V,V),('mismatch',V,A)]:
        step = 1/torch.linalg.matrix_norm(inverse,2).square()
        for noise in ['white','colored']:
            group=[]
            for i in range(12):
                target=torch.Tensor(data[32:288,48*i:48*(i+1)])
                clean=forward@target
                n=torch.randn(clean.shape,generator=torch.Generator().manual_seed(880+i))
                if noise=='colored':
                    for j in range(1,len(n)):
                        n[j]=.85*n[j-1]+np.sqrt(1-.85**2)*n[j]
                obs=clean+n*(clean.norm()/n.norm())*10**(-15/20)
                target=target/obs.std()
                y=obs/obs.std()
                p,c=map(torch.Tensor,estimate_structure_tensor_dip(y.numpy(),(2,1),(4,2)))
                preds={'input':y}
                x=y
                for k in range(30):
                    x=x-step*(inverse.T@(inverse@x-y))
                    if k in (5,29):
                        preds['phys'+str(k+1)]=x
                for mode,model in nets.items():
                    preds[mode]=model(y,p,c,inverse,step,50.,DT,mode)
                values=[float(20*torch.log10(target.norm()/(x-target).norm())) for x in preds.values()]
                assert np.isfinite(values).all()
                group.append(values)
                rows.append([case,noise,i]+values)
                if case=='mismatch' and noise=='colored' and i==5:
                    np.savez(ROOT/'example.npz',target=target.numpy(),**{k:v.numpy() for k,v in preds.items()})
            line=[case,noise]+np.mean(group,axis=0).round(3).tolist()
            print(line,flush=True)
            summary.append(line)
    for name,records in [('scores',rows),('summary',summary)]:
        with (ROOT/(name+'.csv')).open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(['case','noise']+(['tile'] if name=='scores' else [])+list(preds))
            w.writerows(records)

if __name__=='__main__':
    run()
