"""Fixed sections and matched baselines. No reference is passed to the network."""
from joint import *
from score93 import CASES,measurements,load_case,edge_masks,weak_areas,write,summarize,spectrum,norm
import csv


@torch.no_grad()
def run():
    torch.set_num_threads(2)
    rows=[]
    noise=[]
    for name in CASES:
        folder=ROOT/'round1'/name
        folder.mkdir(exist_ok=True)
        data=load_case(name)
        regions=(*edge_masks(data),*weak_areas(data))
        y=torch.Tensor(data['observed'])
        q=(float(data['q']),)*2
        with (ROOT.parent/'T9_3'/name/'scores.csv').open() as f:
            old={int(r['seed']):r for r in csv.DictReader(f) if r['model']=='T93'}
        for seed in SEEDS:
            prior=np.load(ROOT.parent/'T9_3'/name/f'T93_{seed}.npy')
            model=load10(seed)
            out,one,(s,r,g,initial,high)=invert(model,y,q)
            noise.append(dict(section=name,seed=seed,sigma=float(s*y.std()),rho=float(r),
                              sigma_target=float(data['noise'].std()),rho_target=0.0))
            np.save(folder/f'T10_{seed}.npy',out.numpy())
            if seed==91:
                np.savez_compressed(folder/'diagnostics.npz',quality=g.numpy(),
                                    hf_correction=(high*y.std()).numpy())
            outputs={'T93':prior,'T10':out.numpy(),'one_pass':one.numpy(),
                     'plain':invert(load10(seed,'plain'),y,q)[0].numpy(),
                     'white':invert(model,y,q,'white')[0].numpy(),
                     'no_hf':invert(model,y,q,'no_hf')[0].numpy()}
            for key,v in outputs.items():
                result=measurements(data,v,regions)
                if key=='T93':
                    assert max(abs(float(old[seed][k])-val) for k,val in result.items())<1e-4
                rows.append(dict(section=name,seed=seed,model=key,**result))
            print(name,seed,flush=True)
        write(folder/'scores.csv',[r for r in rows if r['section']==name])
    write(ROOT/'round1/noise.csv',noise)
    summary=summarize(rows,['section','model'])
    write(ROOT/'round1/summary.csv',summary)
    for r in summary:
        print(r['section'],r['model'],*[r[k] for k in ('all_db','deep_db','weak_db','hf_db','hf_ratio','quiet_hf_error')])


if __name__=='__main__':
    run()

