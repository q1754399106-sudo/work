"""Local-only Volve sensitivity experiment. No unattenuated target is assumed."""
import os,hashlib,json
from scipy.signal import resample_poly
from validation import OUT, np,torch,SEEDS,invert,load10,inverse,norm,spectrum,export

def fetch(path):
    with path.open('rb') as f: b=f.read(3600)
    assert [int.from_bytes(b[i:i+2],'big') for i in [3216,3220,3224,3504]]==[4000,1126,1,0]
    assert 'RAW PZ PSDM STACK IN PP TIME' in b[:3200].decode('cp500')
    h=np.memmap(path,dtype='u1',mode='r',offset=3600).reshape(-1,4744)
    def header(k,d=4):return h[:,k:k+d].copy().view('>i'+str(d)).ravel()
    il=header(188)
    idx=il==np.median(il)
    assert np.all(il[idx]==10177) and np.array_equal(header(192)[idx],np.arange(1932,2537,2))
    assert all((header(k,2)[idx]==v).all() for k,v in [(108,0),(114,1126),(116,4000)])
    raw=h[idx,240:].copy()
    u=raw.view('>u4').astype(np.int64)
    d=(1.-2.*(u>>31))*((u&0xffffff)/2.**24)*16.**(((u>>24)&127)-64)
    y=resample_poly(d.T,2,1,axis=0)[750:1251].copy()
    assert y.shape==(501,303) and np.isfinite(y).all() and np.all(y.std(0)>0)
    info=dict(file=path.name,inline=10177,first_xl=1932,last_xl=2536,step=2,ntr=303,
              time_s=[1.5,2.5],raw_dt_ms=4,input_dt_ms=2,
              raw_inline_data_sha256=hashlib.sha256(raw.tobytes()).hexdigest())
    (OUT/'field_meta.json').write_text(json.dumps(info,indent=2))
    return y

def coherence(z):
    a=z[:,1:]
    b=z[:,:-1]
    return np.sum(a*b)/(norm(a)*norm(b))

def run(path):
    y=fetch(path)
    rows=[]
    store=dict(observed=y)
    for seed in SEEDS:
        net=load10(seed,'mixed')
        mid=None
        for q in [50.,40.,60.]:
            z,_,aux=invert(net,torch.Tensor(y),(q,q))
            z=z.numpy().astype(float)
            if q==50:mid=z
            fwd=inverse(501,q,q)[0].numpy()@z
            assert np.isfinite(z).all()
            row=dict(section='Volve',seed=seed,model=f'Q{int(q)}',
                rms_gain=norm(z)/norm(y),late_hf_gain=norm(spectrum(z))/norm(spectrum(y)),
                residual=norm(fwd-y)/norm(y),input_adjacent=coherence(y),output_adjacent=coherence(z),
                relative_to_Q50=norm(z-mid)/norm(mid),rho=float(aux[1]),sigma_std=float(aux[0]))
            rows.append(row)
            if seed==91:store[row['model']]=z
            print(seed,q,row['rms_gain'],row['late_hf_gain'],flush=True)
    np.savez_compressed(OUT/'field_local.npz',**store)
    export('field',rows)

if __name__=='__main__':
    from pathlib import Path
    run(next(Path(os.environ['VOLVE_DIR']).glob('*017534.segy')))
