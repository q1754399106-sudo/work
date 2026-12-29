import numpy as np, json, sys
R=sys.argv[1]; Z=np.load(R+'/results/per_seed.npz'); J=json.load(open(R+'/results/raw_results.json',encoding='utf8')); T=np.array([2.7271338552087494,2.8945547647428027]); TN=2.3646242510102993
h=Z['h10']
for wi,nm in enumerate(('F-11 A','F-1 A')):
    x=h[:,204*wi]
    for r in(0,1):
        e,s=x[:,r].T; c2=(e>1000/600)&(e<1000/30); on=c2&(e/s>T[r]); sm=np.median(s)
        print(nm,'res%d'%(r+1),'C2 only %.3f'%c2.mean(),'t_nom %.3f'%(c2&(e/s>TN)).mean(),'t_cal %.3f'%on.mean(),'| median SE %.2f needs %.2f => trace ratio (SE~1/sqrt N) %.0f'%(sm,10/T[r],(sm*T[r]/10)**2),'| mean eta of ON samples',e[on].mean() if on.any() else None,'bias %.2f +- %.2f'%(e.mean()-10,e.std(ddof=1)/600**.5),'bias median %.2f'%(np.median(e)-10))
G=[c for c in J['cells'] if c['group']=='G4']
for r in('res1','res2'):
    a=[c for c in G if c['res']==r and c['eta']==0 and c['AB']['gamma']!=0]; b=[c for c in G if c['res']==r and c['eta']==10 and c['AB']['gamma']==0]
    print(r,'gamma!=0 eta0: false-on>0.05 in %d/%d, max %.3f, |mean|>1 in %d, >1.667 in %d'%(sum(c['p_on']>.05 for c in a),len(a),max(c['p_on'] for c in a),sum(abs(c['mean'])>1 for c in a),sum(abs(c['mean'])>1.667 for c in a)))
    for rho in(1,.97,.9,.7,.3,0): print('   rho',rho,'p10 range',[round(f(c['p_on'] for c in b if c['AB']['rho']==rho),3) for f in(min,max)],'cells>=.5: %d/6'%sum(c['p_on']>=.5 for c in b if c['AB']['rho']==rho))
    x=[c for c in G if c['res']==r and c['method']=='R1@t_cal']; print('  closed form |bias-mean| at eta0 rho=1: max %.2f'%max(abs(c['mean']-c['closed_form']['bias']) for c in x if c['eta']==0 and c['AB']['rho']==1))
    g=[c for c in G if c['res']==r and c['eta']==0]; print('  gcrit range',min(min(c['closed_form']['abs_gamma_minus'],c['closed_form']['abs_gamma_plus']) for c in g),max(max(c['closed_form']['abs_gamma_minus'],c['closed_form']['abs_gamma_plus']) for c in g))
# paired loss difference always-on vs gate at eta 4,10, and worst-case cells by loss vs OFF
for c in J['cells']:
    if c['method']=='R1@t_cal' and c['group'] in('G1','G5','G7','G8') and c['eta']:
        d=c['loss']['UQWSym20']; 
        if d['delta']>0: print('gate worse than OFF:',c['group'],c['window_set'],c['res'],'eta',c['eta'],'c',c['colour'],'rel %+.3f ci'%(d['delta']/d['L_off']),[round(q/d['L_off'],3) for q in d['delta_ci']])
j=[c['jk_over_sd'] for c in J['cells'] if c['group']=='G1' and c['method']=='R1@t_cal']; print('jk/sd G1 R1 range',min(j),max(j))
