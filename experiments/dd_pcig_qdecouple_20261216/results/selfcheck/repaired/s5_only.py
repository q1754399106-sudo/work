"""Separate S5-only oracle. No production import."""
import os,sys,json,hashlib
from pathlib import Path
p=Path(__file__).resolve().parents[1]/'review_probe_v3'
assert hashlib.sha256((p/'pk3.py').read_bytes()).hexdigest()=='269f0fbdd219515f5a98d682d8413c3ddca430cdb58af48d7d3956dce6b59161'
sys.path.insert(0,str(p))
import pk3,pk
M=pk3.mats({e:pk.cst(e/1000) for e in (0,10)},basis=1)
out=[]
for seed in range(300001,300011):
    r=pk.refl(seed)
    for e in (0,10):
        E={w:pk.EB(M[w][e,0],r) for w in M}
        for w in pk3.RES:
            h,s=pk.reads(E[w],E['anc'],pk.design(pk3.W,w)[0][None])
            out.append([seed,e,w,h[0],s[0]])
Path(sys.argv[1]).write_text(json.dumps(out,allow_nan=False))
