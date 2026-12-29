import numpy as np,csv
def read(n):return list(csv.DictReader(open(n+'.csv')))
real=[r for r in read('neural_audit') if r['k']=='1']
swap=read('swap')
gr=[r for r in read('gradient') if r['source'] in ['A2','A4','A5']]
assert len(real)==len(swap)==len(gr)==18
assert max(abs(float(a['grad_beta'])-float(b['sum_grad_beta'])) for a,b in zip(real,gr))<2e-5
print('replay max diff',max(float(r['replay_max_diff']) for r in read('neural_audit')))
cols=['grad_beta','Q_phys_only','Q_prior_only','Q_actual','phys_Q_RMSE','actual_Q_RMSE']
with open('intervention.csv','w',newline='') as f:
    w=csv.writer(f);w.writerow(['waveform','case','kind',*cols])
    for label,a in [('estimated',real),('true',swap)]:
        for case in ['control','marmousi']:
            for m in ['A2','A4','A5','all']:
                b=[r for r in a if r['case']==case and (m=='all' or r['kind']==m)]
                avg=np.mean([[float(r[k]) for k in cols] for r in b],0)
                print(label,case,m,avg.round(3))
                w.writerow([label,case,m,*avg])
        for k in ['Q_phys_only','Q_actual','phys_Q_RMSE','actual_Q_RMSE']:
            v=np.array([float(r[k]) for r in a]);print(k,v.min(),v.max())
for case in ['control','marmousi']:
    print(case,np.mean([[float(r[k]) for k in ['Q_mismatch','wave_error','noise','sum_grad_beta']] for r in gr if r['case']==case],0))
    print([round(float(a['Q']),3) for a in read('paths') if a['case']==case and a['obs']=='15dB' and a['method']=='joint5' and a['q0']=='55' and a['phase']=='Q'])
