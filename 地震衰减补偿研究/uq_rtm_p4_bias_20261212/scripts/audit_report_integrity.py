"""Validate all P4 experiment outputs, and compare native P3 replay against frozen P3 values."""
from pathlib import Path
import csv,json,math,hashlib,sys
from collections import Counter
P=Path(__file__).resolve().parents[1]
R=P/'results'
def read(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def check(x,msg):
    if not x: raise ValueError(msg)
def near(x,y,tol=1e-10):
    return math.isclose(float(x),float(y),rel_tol=tol,abs_tol=tol)
def sha(p):
    return hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
for line in (R/'design_sha256.txt').read_text(encoding='utf-8-sig').splitlines():
    h,f=line.split()
    check(sha(P/f if f.endswith('md') else P/'scripts'/f)==h.lower(),f)
a=read('estimators.csv')
b=read('decisions.csv')
check(len(a)==len({(r['case'],r['est']) for r in a})==90,'estimator rows')
check(len(b)==len({tuple(r[k] for k in ['case','est','gate','op','phase']) for r in b})==660,'decision rows')
for r in a:
    check(near(float(r['mean'])-float(r['truth']),r['bias']),'bias')
    check(near(float(r['valid'])/2000*float(r['cover_valid']),r['cover_all']),'coverage')
    check(float(r['rmse'])>=abs(float(r['bias'])) and int(r['n'])==2000,'RMSE')
baseline={r['case']:float(r['L2']) for r in b if r['op']=='R0'}
check(len(baseline)==10,'base')
for r in b:
    check(near(float(r['L2'])-baseline[r['case']],r['delta']),'pair')
    check(0<=float(r['worse'])<=float(r['on'])<=1 and int(r['n'])==2000,'gate')
rows=read('p3_folds.csv')
check(len(rows)==32 and all(r['sign']==r['idv1']==str(int(float(r['invq1000'])>0)) for r in rows),'sign agreement')
print('P4.1: 90 estimators, 660 decisions, 32 fold checks OK')
for name,n,m in [('p42',8,5),('p43',10,7)]:
    d=read(name+'.csv')
    check(len(d)==len(set((r['case'],r['method']) for r in d))==n*m,'JS matrix')
    ref={r['case']:float(r['mean_L2']) for r in d if r['method']=='0'}
    for r in d:
        check(0<=int(r['worse_than_R0'])<=int(r['on'])<=1000-int(r['invalid_pairs']) and int(r['n'])==1000,'gate')
        check(near(float(r['mean_L2'])-ref[r['case']],r['delta_R0']),'JS delta')
    print(name,len(d),'decision rows OK')
mfile=P/'p4_native.m'
msrc=mfile.read_text('utf-8')
for token in ['if fixphase, H=conj(H); end','r_hat = H .* y_te;', 'exp((-pi * f * dt_2w - 1i * k_disp * dt_2w) * eta_te)', 'onCleanup(@()rng(saved_rng))']:
    check(msrc.count(token)==1,token)
print('Native code sha256',sha(mfile))
native=R/'p4_native_pair.json'
if not native.exists():
    print('Native MATLAB replay pending. No native result certified.')
    sys.exit(0 if '--preflight' in sys.argv else 2)
raw=json.loads(native.read_text(encoding='utf-8'))
check(raw['fixed_closure']<1e-12 and raw['legacy_closure']>.1,'closure')
base=json.loads((R/'p3_reference.json').read_text(encoding='utf-8'))
def compare(x,y):
    if isinstance(x,dict):
        check(set(x)==set(y),'fields')
        for k in x: compare(x[k],y[k])
    elif isinstance(x,(float,int)): check(near(x,y,1e-8),f'replay {x} {y}')
    else: check(x==y,'replay metadata')
compare(base,raw['legacy'])
out=[]
for k,orig in raw['legacy']['regimes'].items():
    fix=raw['fixed']['regimes'][k]
    compare({j:v for j,v in orig.items() if j!='variants'},{j:v for j,v in fix.items() if j!='variants'})
    check(set(orig['variants'])==set(fix['variants']),'methods')
    for name,v in orig['variants'].items():
        w=fix['variants'][name]
        check(near(v['slope_mae_mean'],w['slope_mae_mean']),'magnitude')
        if name=='R0_Eq': compare(v,w)
        out.append(dict(case=k,op=name,**{'old_'+i:q for i,q in v.items()},**{'new_'+i:q for i,q in w.items()},delta_L2=w['rel_L2_mean']-v['rel_L2_mean']))
check(len(out)==160,'160 comparisons')
with (R/'native_delta.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('MATLAB',raw['version'],'8 x 20 variants verified. Legacy reproduces P3. Magnitudes invariant.')
