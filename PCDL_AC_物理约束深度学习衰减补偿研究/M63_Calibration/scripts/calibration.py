import numpy as np,json,csv,hashlib
from pathlib import Path
def features(y,s,r):
    y=np.asarray(y,dtype=np.float64)
    def rms(v):return np.sqrt(np.mean(v*v,axis=(1,2)))
    y=y/rms(y)[:,None,None]
    a=np.ones(len(y))*s/96
    d,x=[rms(np.diff(y,axis=k)) for k in [1,2]]
    h,l=[rms(np.diff(y,n=2,axis=k)) for k in [1,2]]
    return np.column_stack([r,a,d,x,h,l,r*a,r*r,a*a,x*x,d*d,d*x,r*d,r*x,rms(y[:,128:])])
def fit():
    base=Path('../M62_Adaptive')
    z=np.load(base/'data/test.npz')
    y,c=z['D_obs'],z['D_clean_att']
    X=[];Y=[]
    for seed in range(61001,61004):
        for row in csv.DictReader(open(base/f'results/{seed}.csv')):
            if row['arm']!='raw':continue
            i,s=int(row['parent']),int(row['start'])
            for v,p,k in [(y,'proxy','actual_noise'),(c,'clean_proxy',None)]:
                X.append(features(v[i:i+1,s:s+256],s,np.array([float(row[p])]))[0])
                Y.append(float(row[k]) if k else 0.)
    X=np.array(X);Y=np.array(Y)
    np.savez('results/calibration.npz',X=X,Y=Y)
    mu=X.mean(0);sd=X.std(0);Z=(X-mu)/sd
    b=np.linalg.solve(Z.T@Z+np.eye(len(mu)),Z.T@(Y-Y.mean()))
    Path('cal.json').write_text(json.dumps(dict(mean=mu.tolist(),sd=sd.tolist(),coef=b.tolist(),offset=Y.mean(),n=len(Y)),indent=2))
    print('fit',X.shape)
if __name__=='__main__':fit()
