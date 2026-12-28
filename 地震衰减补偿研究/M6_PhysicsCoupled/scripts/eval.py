from train import *
import csv
from metrics_jointq import evaluate_joint_section,evaluate_volve_well
from scipy.ndimage import uniform_filter,binary_erosion,distance_transform_edt
from scipy.io import loadmat
from physics_jointq import estimate_noise_sigma

def rms(z):return np.sqrt(np.mean(z**2))
def ssim(a,b):
    smooth=lambda x:uniform_filter(x,size=7)
    x,y=smooth(a),smooth(b)
    c=(.01*np.ptp(b))**2+1e-12
    return np.mean(((2*x*y+c)*(2*(smooth(a*b)-x*y)+9*c)/((x*x+y*y+c)*(smooth(a*a)+smooth(b*b)-x*x-y*y+9*c)))[3:-3,3:-3])
def phase(a,b):
    A,B=[np.fft.rfft(u,axis=0) for u in (a,b)]
    return np.average(np.abs(np.angle(A*B.conj(),deg=True)),weights=abs(B)**2)
def boundary(mask):
    return mask^binary_erosion(mask)
def metrics(a,b,z,d,beta,y,c,tag):
    m=evaluate_joint_section(a,b,d,beta,y,anom_mask=beta>100/42)
    f=lambda u:np.fft.rfft(u,axis=0)[62:98]
    m.update(rel=rms(a-d)/rms(d),SSIM=ssim(a,d),phase=phase(a,d),hf_rel=rms(abs(f(a)-f(d)))/max(rms(abs(f(d))),1e-10),noise=rms(a-z)/max(rms(y-c),1e-10),change=rms(a-y))
    if tag=='shadow':
        true=beta>2.5;guess=b>2.5
        sh=np.s_[131:,40:88]
        e,g=boundary(true),boundary(guess)
        dist=.5*(distance_transform_edt(~g)[e].mean()+distance_transform_edt(~e)[g].mean()) if g.any() else np.hypot(*b.shape)
        m.update(body=np.mean(abs(100/b[true]-25)),edge=dist,shadow=np.mean(abs(100/b[sh]-95)),false_low=guess[sh].mean(),shadow_snr=20*np.log10(rms(d[sh])/rms(a[sh]-d[sh])),miss=int(not g.any()))
    return m

def loadnet(name):
    stage,arch,arm,seed=name.split('_')
    net=Net(arch,arm).to(dev)
    net.load_state_dict(t.load('checkpoints/'+name+'.pt',map_location=dev,weights_only=True))
    return net.eval()
def save(path,rows):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,sorted(set().union(*(r.keys() for r in rows))))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)

@t.no_grad()
def evaluate(name,root,split):
    path=Path('results',name+'_'+split+'.csv')
    if path.exists():return
    net=loadnet(name)
    data=np.load(root/(split+'.npz'))
    meta=json.load(open(root/(split+'_meta.json')))
    y,c,d,b=[data[k] for k in ('D_obs','D_clean_att','D_sta','beta_true')]
    rows=[]
    for i in range(0,len(y),4):
        def input4(a):return t.from_numpy(a[i:i+4]).to(dev)
        x=features(input4(y))
        t.cuda.synchronize();start=time.perf_counter()
        out=net(x)
        t.cuda.synchronize();ms=(time.perf_counter()-start)*1000/len(x)
        clean=net(features(input4(c)))['d_hat'].cpu().numpy()
        pred=out['d_hat'];beta=out['beta_hat']
        residual=forward_operator(pred,100/beta)-x[:,0]
        for j in range(len(x)):
            k=i+j;tag=meta[k]['regime']
            a=pred[j].cpu().numpy()
            bb=beta[j].cpu().numpy()
            m=metrics(a,bb,clean[j],d[k],b[k],y[k],c[k],tag)
            rows.append(dict(idx=k,parent=meta[k]['parent'],regime=tag,ms=ms,physics=float(residual[j].square().mean().sqrt()),**m))
    save(path,rows)
    print(path,flush=True)

@t.no_grad()
def field(name,root):
    path=Path('results',name+'_field.csv')
    if path.exists():return
    net=loadnet(name)
    a=loadmat(root/'inputs/posthoc_curtain.mat',squeeze_me=True)
    b=loadmat(root/'analysis/posthoc_references.mat',squeeze_me=True)
    tw=a['tw'];dt=float(np.median(np.diff(tw)))
    assert np.allclose(tw,b['tw']) and np.allclose(np.diff(tw),dt)
    obs=a['D'].astype('float32');scale=rms(obs);obs=obs/scale
    x=features(t.tensor(obs[None],device=dev),dt)
    rows=[]
    for mode in ['input','relative','absolute']:
        if mode=='absolute':x[:,-2]=t.tensor(tw/1.02,device=dev)[:,None]
        o=net(x,dt=dt,offset=float(tw[0]),ref=.5/dt)
        pred=obs if mode=='input' else o['d_hat'][0].cpu().numpy()
        m=evaluate_volve_well(pred,obs,dt,tw,a['idx'].astype(int)-1,b['ref1'],b['w1'].astype(bool))
        rows.append(dict(mode=mode,phase_change=phase(pred,obs),noise_proxy=estimate_noise_sigma(pred)/estimate_noise_sigma(obs),**m))
    save(path,rows)

if __name__=='__main__':
    root=Path(sys.argv[1]);stage=sys.argv[2]
    for p in sorted(Path('results').glob(stage+'_*_*_*.json')):
        for split in sys.argv[3:]:
            if split!=stage and p.stem.split('_')[2] not in ['base','full','noTS','noB']:continue
            if split=='field':field(p.stem,Path(os.environ['VOLVE']))
            else:evaluate(p.stem,root,split)

