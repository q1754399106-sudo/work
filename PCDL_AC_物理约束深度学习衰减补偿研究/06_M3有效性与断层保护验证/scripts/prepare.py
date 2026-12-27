"""Reproduce the repository's prep_marmousi2_p2.m from SEG's original archive."""
import sys, hashlib, tarfile
from pathlib import Path
import numpy as np
from scipy.io import savemat

SHA='b6fe8d10ce6a6dfadf203a8d0e1a040ce9f2c6cb52c1366193d35113d61797fe'
def prepare(src):
    with open(src,'rb') as fp:
        assert hashlib.file_digest(fp,'sha256').hexdigest()==SHA, 'archive hash mismatch'
    name='MODEL_P-WAVE_VELOCITY_1.25m.segy'
    with tarfile.open(src,'r:gz') as outer:
        obj=next(x for x in outer if x.isfile() and x.name.endswith((name,name+'.tar.gz')))
        raw=outer.extractfile(obj)
        if obj.name.endswith('.gz'):
            with tarfile.open(fileobj=raw,mode='r|gz') as inner:
                rec=inner.extractfile(next(x for x in inner if x.isfile() and x.name.endswith(name))).read()
        else:
            rec=raw.read()
    words=np.frombuffer(rec,dtype='>u4',offset=3600).reshape(13601,2861)
    model=np.empty((280,1360),dtype='f4')
    for x in range(0,1360,40):
        u=words[x*10:x*10+400,60:2860].astype('int64')
        v=(1-2*(u>>31))*(u&0xffffff)/2**24 * np.exp2((((u>>24)&127)-64)*4.)
        v[u==0]=1500
        model[:,x:x+40]=(1/(1/np.maximum(v,300)).reshape(40,10,280,10).mean(3).mean(1)).T
    assert 300<=model.min()<model.max()<10000
    out=Path(src).with_name('marmousi2_vp_12p5m_full.mat')
    savemat(out,dict(vp_12p5=model,dx_m=12.5,source_sha256=SHA))
    print(out,model.shape,model.min(),model.max())
if __name__=='__main__':
    prepare(sys.argv[1])
