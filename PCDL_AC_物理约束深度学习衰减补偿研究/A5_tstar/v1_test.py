from run import *
sys.path.insert(0,str(root.parent/'Section_v1'))
import evaluate as score
out=root/'v1'
out.mkdir(exist_ok=True)
@t.no_grad()
def run_case(case):
    obs=np.load(score.ROOT/case/'observed.npy')
    scale=np.sqrt(np.mean(obs**2))
    y=t.as_tensor(obs/scale,dtype=t.float32,device='cuda')
    assert y.shape==(501,481)
    rows=[]
    for kind in ['A2','A4','A5']:
        for seed in [73,74,75]:
            net=Net(kind).cuda()
            net.load_state_dict(t.load(f'{kind}_{seed}.pt',weights_only=True))
            net.eval()
            for mode,q0 in [('free',55),('fixed55',55),('known50',50)]:
                # Use complete time histories. Overlap 4 traces at internal lateral boundaries.
                parts=[];maps=[]
                for j in range(0,481,24):
                    start=max(0,j-4);s=slice(j-start,j-start+24)
                    z,p,st=net(y[None,:,start:j+28],mode!='free',.002,q0)
                    parts.append(z[0,:,s])
                    if mode=='free':maps.append(t.stack([100/a[1][0,:,s] for a in st]))
                pred=t.cat(parts,1).cpu().numpy().astype(float)*scale
                label=f'{case}_{kind}_{seed}_{mode}'
                np.save(out/(label+'.npy'),pred)
                if maps:np.save(out/(label+'_Q.npy'),t.cat(maps,-1).cpu().numpy())
            print(case,kind,seed)
    d=score.load_case(case)
    assert np.array_equal(obs,d['observed'])
    mat=wang.explicit_matrix(t.full((501,1),50.,dtype=t.float64),dt=.002)[0].numpy()
    err=np.linalg.norm(mat@d['reference']-d['attenuated'])/np.linalg.norm(d['attenuated'])
    print('Wang relative error',err)
    assert err<1e-6
    for path in sorted(out.glob(case+'_*_*.npy')):
        if path.stem.endswith('_Q'):continue
        _,kind,seed,mode=path.stem.split('_')
        for r in score.assess(d,np.load(path)):rows.append([case,kind,seed,mode,*r])
    for r in score.assess(d,obs):rows.append([case,'input',0,'raw',*r])
    with open(out/(case+'.csv'),'w',newline='') as f:
        w=csv.writer(f);w.writerow(['case','kind','seed','mode','region','SNR','corr','norm']);w.writerows(rows)
if __name__=='__main__':
    for case in ['control','marmousi']:run_case(case)
