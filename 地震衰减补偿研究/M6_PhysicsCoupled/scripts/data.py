from train import *
import datasets_multisurvey as ds
import physics_jointq as p
from scipy.io import loadmat
def make(root,split,n):
    rng=np.random.default_rng(dict(train=2026122601,val=2026122602,pilot=880001,dev=880002,confirm=880003,legacy=2026122603)[split])
    rows=[]
    main=split in ('train','val')
    for j in range(1 if main else 4):
        for i in range(n):
            fam=ds.SURVEY_FAMILIES[i%6]
            qa='GasChimneyAnomaly' if j==2 else str(rng.choice(ds.Q_ARCHETYPES,p=[.22,.28,.18,.17,.15]))
            nr=str(rng.choice(['white','colored_corr','colored_coherent'],p=[.35,.45,.2])) if main else ('white' if j==0 else ('colored_corr' if i%3 else 'colored_coherent'))
            lo,hi=(2,20 if split=='train' else 18) if main else [(5,15),(5,15),(5,14),(0,5)][j]
            r=ds.synthesize_section(fam,qa,nr,float(rng.uniform(lo,hi)),256,128,.004,125.,rng)
            r['meta'].update(regime='T1'+'abcd'[j] if not main else split,parent=f'{split}-{j}-{i}')
            rows.append(r)
    ds._pack_samples(rows,root,split)
def extra(root):
    rng=np.random.default_rng(880004);rows=[]
    def add(tag,parent,**kw):
        r=ds.synthesize_section(ds.SURVEY_FAMILIES[len(rows)%6],'GasChimneyAnomaly','colored_coherent',10,256,128,.004,125.,rng,**kw)
        r['meta'].update(regime=tag,parent=parent)
        rows.append(r)
    for i in range(6):
        q=np.full((256,128),95.)
        q[65:131,40:88]=25
        add('shadow','S'+str(i),custom_q=q)
        add('T3','G'+str(i),use_gsls=True)
    for tag,file in [('T2a','marmousi2_vp_12p5m_full.mat'),('T2b','viking_initial_vp_12.5m.npy')]:
        if not (root/file).exists(): print('missing',file);continue
        vp=loadmat(root/file)['vp_12p5'] if tag=='T2a' else np.load(root/file)
        for r in ds._extract_real_vp_reflectivity_patches(vp.astype(float),12.5,t_start_s=0.)[:16]:
            if np.linalg.norm(r)<1e-9: print('zero energy',tag);continue
            add(tag,tag,custom_refl=r)
            rows[-1]['meta']['deep_ratio']=float(np.linalg.norm(r[128:])/np.linalg.norm(r))
    ds._pack_samples(rows,root,'extra')
if __name__=='__main__':
    root=Path(sys.argv[1]);root.mkdir(exist_ok=True,parents=True)
    for arg in sys.argv[2:]:
        if arg=='extra':extra(root)
        else:
            split,n=arg.split('=')
            make(root,split,int(n))
