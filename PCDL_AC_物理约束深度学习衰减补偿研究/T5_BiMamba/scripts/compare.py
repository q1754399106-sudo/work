import torch,json
from pathlib import Path
import csv
rows=[]
for mode in ('X1on','Local','Uni','Bi'):
    path=Path('out')/f'61001_5_30_{mode}_30_48.json'
    r=json.loads(path.read_text())
    signature=[r[k] for k in ('hash','F','lat','seed','epochs','width','h')]
    if not rows: base=signature
    assert base==signature
    m=r['metrics']
    assert not m['peak_pick_failed']
    rows.append([mode,m['snr_full'],100*m['peak_rel_amp_err'],m['E_both'],m['throw_abs_err_ms']])
    print(rows[-1])
    if mode!='X1on':
        weights=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
        changes=[(v-torch.arange(1.,5.).log()).abs().max().item() for k,v in weights.items() if k.endswith('log_A')]
        print(changes)
        assert len(changes)==4 and min(changes)>0
with open('summary.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','SNR_dB','peak_error_pct','E_both','throw_error_ms'])
    w.writerows(rows)
