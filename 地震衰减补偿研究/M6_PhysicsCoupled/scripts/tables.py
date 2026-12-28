from stats import *
from collections import defaultdict
def summarize(stage):
    def group(data,fields,nums,file):
        by=defaultdict(list)
        for row in data:by[tuple(row[f] for f in fields)].append(row)
        rows=[]
        for k,v in sorted(by.items()):
            r=dict(zip(fields,k));r['n']=len(v)
            for key in nums.split():
                a=[float(i[key]) for i in v if i.get(key,'')!='']
                r[key]=np.mean(a) if a else ''
            rows.append(r)
        if rows:export(stage+'_'+file+'.csv',rows)
    for split,cols,g in [('extra','snr_full beta_rmse q_mape_pct tstar_rmse_ms noise physics hf_rel body edge miss false_low shadow shadow_snr','regime'),('field','well_L0 well_max_r well_lag_ms phase_change lat_coh_deep noise_proxy oob_growth_vs_obs deep_spec_centroid_hz','mode')]:
        data=[]
        for p in R.glob(stage+'_*_'+split+'.csv'):
            if len(p.stem.split('_'))!=5:continue
            for r in read(p):
                r['model']='_'.join(p.stem.split('_')[1:3]);data.append(r)
        group(data,['model',g],cols,split+'Means')
    for name,g,cols in [('interventions',['model','mode'],'snr start relative beta'),('confusion',['model','q'],'similarity qhat'),('transfer',['model','regime','mode'],'snr beta')]:
        p=R/(stage+'_'+name+'.csv')
        if not p.exists():continue
        data=read(p)
        for r in data:
            if 'name' in r:r['model']='_'.join(r['name'].split('_')[1:3])
        group(data,g,cols,name+'Means')
    if stage=='pilot':
        data=[json.loads(l) for l in open(R/'aci.jsonl')]
        for r in data:
            r['direct']=read(R/f"pilot_{r['arch']}_base_{r['seed']}_pilot.csv")[r['index']]['snr_full']
        group(data,['arch'],'snr direct seconds','aciMeans')
    lines=['# '+stage+' 全量模型表','', '时间按单轮训练含验证和批量推理折算。负梯度占比按各轮首批统计。','',
    '|模型|SNR dB|β RMSE|相位 °|噪声倍数|残差 RMS|尾部 dB|负梯度 %|参数|峰值 MB|秒/轮|毫秒/张|','|---|'+11*'---:|']
    for r in read(R/(stage+'_summary.csv')):
        lines.append('|'+r['model']+'|'+'|'.join(f"{float(r[k])*(100 if k=='neg' else 1):.4f}" if k!='params' else r[k] for k in 'snr_full beta_rmse phase noise physics tail neg params MB epoch_s ms'.split())+'|')
    lines+=['','## 按母模型配对区间','','|方法|参照|SNR 差 [95% CI]|β 差 [95% CI]|双胜种子数|','|---|---|---|---|---|']
    for r in read(R/(stage+'_paired.csv')):
        def cell(k):return f"{float(r[k]):+.4f} [{float(r[k+'_lo']):+.4f}, {float(r[k+'_hi']):+.4f}]"
        lines.append('|'+r['left']+'|'+r['right']+'|'+cell('snr_full')+'|'+cell('beta_rmse')+'|'+r['wins']+'|')
    Path('reports',stage+'_tables.md').write_text('\n'.join(lines),encoding='utf8')
if __name__=='__main__':summarize(sys.argv[1])
