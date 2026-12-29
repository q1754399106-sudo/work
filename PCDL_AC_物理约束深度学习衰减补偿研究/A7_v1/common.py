import torch as t, torch.nn as nn, numpy as np, csv
import wang
from pathlib import Path
root=Path(__file__).resolve().parent
dev='cuda' if t.cuda.is_available() else 'cpu'
t.set_num_threads(3)
t.backends.cuda.matmul.allow_tf32=False
N=501
def write(name,rows):
    with open(root/name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mat(b):
    return wang.explicit_matrix((100/b[:,None,None]).expand(-1,N,1),dt=.002)
def power(x):
    return x.square().mean((-2,-1))
def wmat(f):
    s=t.arange(N,device=f.device,dtype=f.dtype)*.002
    u=(np.pi*f[:,None,None]*(s[:,None]-s[None,:]))**2
    return (1-2*u)*t.exp(-u)

