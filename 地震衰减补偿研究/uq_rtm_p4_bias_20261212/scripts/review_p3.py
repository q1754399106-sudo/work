"""Recheck P3 folds. Generate an isolated MATLAB comparison, never edit the historical files."""
from pathlib import Path
import argparse,hashlib,json,csv
from urllib.request import urlopen
from urllib.parse import quote
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parents[1]
REV='uq_rtm_p3_rev_20261209'
BASE='2f832e5bb0fe7a4cfdf8eecf0625ed7e502fce62'
HASH={
'rev_a1_strict_cv_and_id.json':'f1da22131b9286ff1223c9f159234802140bc672d41e8df51cab77c10a9f65b9',
'rev_b_viking_wc_prospective.json':'a081c7794e972350be7645935f42644d7e9c63d57549a90c1642a67590813d7b',
'rev_part_a2_factorial_and_sigmaq.m':'3f53a4985749f68a5df577af5ed97cab4b245dc6dc4c34735365beb2fee5d2b4',
'p3_rev_utils.m':'99f29b2de3d4d24e38e05c05a4b935541c832baa5fd0f8ee94cd5a8f431f0502',
'uq_rtm_p2_core.m':'0c2a84d289256ab17dfc2290632e6007895066468c3f36a2877962d2074a069a'}
def read(name):
    module='uq_rtm_p2_geophysics_20261207' if name.startswith('uq_rtm_p2') else REV
    rel=Path(module)/('scripts' if name.endswith('.m') else 'results')/name
    f=(args.source/name) if args.source else ROOT.parent/rel
    if f.is_file():
        data=f.read_bytes()
    elif args.fetch:
        data=urlopen('https://raw.githubusercontent.com/q1754399106-sudo/work/'+BASE+'/'+quote('地震衰减补偿研究/'+rel.as_posix()),timeout=40).read()
    else:
        raise FileNotFoundError(f'{f} unavailable, use --fetch to read pinned GitHub files')
    if hashlib.sha256(data).hexdigest()!=HASH[name]:
        data=data.replace(b'\r\n',b'\n')
    if hashlib.sha256(data).hexdigest()!=HASH[name]:
        raise ValueError('hash mismatch: '+name)
    return data.decode('utf-8')

def review():
    old=json.loads(read('rev_a1_strict_cv_and_id.json'))['p3_lines']
    wc=json.loads(read('rev_b_viking_wc_prospective.json'))
    rows=[]
    for tag,item in {**old,'viking_wc':wc}.items():
        new=tag=='viking_wc'
        f=item['folds']
        xs=f['train_invq1000_ols' if new else 'train_invq1000_ols_strict']
        gated=item['strict_8block_cv']['id_rule_v1'] if new else item['cv_strict_fold_id_rule_v1']['methods']
        base=item['strict_8block_cv' if new else 'cv_strict_fold_clamped_ungated']['R0_Eq']
        for i,x in enumerate(xs):
            rows.append(dict(window=tag,fold=i+1,invq1000=x,sign=int(x>0),idv1=int(f['train_id_v1'][i]),
                R0_Eq=base['slopes'][i],**{m:gated[m]['slopes'][i] for m in ('W1b20','UQWSym20','UQWSym20_MU')}))
    with (ROOT/'results/p3_folds.csv').open('w',encoding='utf-8',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('P3 sign agreement:',sum(r['sign']==r['idv1'] for r in rows),'/',len(rows))

def matlab(folder):
    folder.mkdir(exist_ok=True,parents=True)
    for name in ['uq_rtm_p2_core.m','p3_rev_utils.m']:
        (folder/name).write_text(read(name),encoding='utf-8')
    src=read('rev_part_a2_factorial_and_sigmaq.m')
    mc=src[src.index('function MC = run_synthetic_mc'):src.index('function M_out = run_marmousi2_sigma_check')]
    line='H = (A + d .* P) ./ (1.0 + d);'
    assert mc.count(line)==1
    for mode in ['legacy','fixed']:
        name='p4_'+mode
        body=mc.replace('function MC = run_synthetic_mc','function MC = '+name,1)
        if mode=='fixed':
            body=body.replace(line,line+'\nH = conj(H); % inverse phase only, matches the negative-phase synthetic forward')
        (folder/(name+'.m')).write_text(body,encoding='utf-8')
    (folder/'replay_p4.m').write_text("""function replay_p4()
core = uq_rtm_p2_core(); U = p3_rev_utils();
s20 = double(single(core.gain_s_exact(20)));
a = p4_legacy(2000,20261209,0.447,s20,core,U);
b = p4_fixed(2000,20261209,0.447,s20,core,U);
assert(abs(a.regimes.SC_White_HomogQ.variants.ung_a0_det0.rel_L2_mean - 0.50307)<1e-5);
assert(abs(a.regimes.SC_White_HomogQ.est_invq1000_mean-b.regimes.SC_White_HomogQ.est_invq1000_mean)<1e-12);
U.write_json_atomic('p4_native_pair.json',struct('legacy',a,'fixed',b));
end
""",encoding='utf-8')
    print('MATLAB replay generated, NOT executed:',folder)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,help='flat directory of pinned source files')
    p.add_argument('--fetch',action='store_true')
    p.add_argument('--matlab',type=Path,help='new empty scratch folder for optional MATLAB replay')
    args=p.parse_args()
    review()
    if args.matlab:
        if args.matlab.exists() and any(args.matlab.iterdir()):
            raise ValueError('use an empty output directory')
        matlab(args.matlab)
