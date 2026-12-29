import json,re,sys,itertools
R=sys.argv[1]; J=json.load(open(R+'/results/raw_results.json',encoding='utf8')); L=open(R+'/03_EXECUTION_REPORT.md',encoding='utf8').read().split('\n')
C=J['cells']; i0=L.index('## 3 全量结果主表'); i1=L.index('## 4 阶梯边际归因')
num=lambda s:[float(x) for x in re.findall(r'(?<![A-Za-z0-9_.])-?\d+\.?\d*(?:e[+-]?\d+)?',s)]
def flat(v):
    if v is None or isinstance(v,(str,bool)): return []
    if isinstance(v,dict): return [x for y in v.values() for x in flat(y)]
    if isinstance(v,list): return [x for y in v for x in flat(y)]
    return [float(v)]
cols=None;n=0;bad=0;res=[];notes=[];cell=0
for l in L[i0:i1]:
    if l.startswith('### '): cell+=1; cur=[]
    elif l.startswith('|method'): cols=l.strip('|').split('|')
    elif l.startswith('|---') or not l.strip(): continue
    elif l.startswith('|'):
        v=l.strip('|').split('|'); c=C[n]; n+=1; assert len(v)==len(cols) and v[0]==c['method'],(n,v[0])
        for k,x in zip(cols[1:],v[1:]):
            t=c['loss'][k] if k in c['loss'] else c[k]
            if x=='—': ok=t is None
            else:
                x2=re.sub(r'(?:^|/ )\s*(?:2\.5|16|50|84|97\.5)=',' =',x); a=num(x2); b=flat(t); ok=len(a)==len(b) and all(abs(p-q)<=1e-8*max(1,abs(q)) for p,q in zip(a,b))
            if not ok: bad+=1; print('MISMATCH',n,k,x,t) if bad<6 else None
    elif l.startswith('反超主推'): notes.append(l)
print('report rows',n,'json rows',len(C),'cells',cell,'field mismatches',bad,'notes',len(notes),'columns',cols)
# own overtaking check
key=lambda c:json.dumps([c[k] for k in('group','window_set','wavelet','whitened','snr_db','hmax','velocity','overburden','eta','colour','AB','res')])
mis=0
for g,(k,it) in zip(notes,itertools.groupby(C,key)):
    it=list(it); m=[x for x in it if x['method']=='R1@t_cal'][0]
    for x in it:
        if x is m: continue
        s=[]
        if abs(x['mean']-x['eta'])<abs(m['mean']-m['eta']): s.append('绝对偏差')
        if x['sd']<m['sd']: s.append('SD')
        if (x['p_on']>m['p_on']) if x['eta'] else (x['p_on']<m['p_on']): s.append('开启率')
        for o in x['loss']:
            if x['loss'][o]['mean']<m['loss'][o]['mean']: s.append(o)
        seg=[q for q in g.split('　',1)[1].split('；') if q.startswith(x['method']+' ')]; have=re.sub('（持平）','',seg[0].split(' ',1)[1]).split('、') if seg else []
        have=[h for h in have if h in('绝对偏差','SD','开启率','W1b20','UQWSym20','ideal')]
        if set(have)!=set(s): mis+=1; print('NOTE DIFF',k,x['method'],have,s) if mis<5 else None
print('overtaking-note mismatches',mis)
f=lambda **q:[c for c in C if all((c['AB'][a[3:]] if a.startswith('AB_') else c[a])==b for a,b in q.items())]
print('\n-- G1 c=0 losses UQWSym20 / W1b20 rel to OFF')
for r in('res1','res2'):
    for e in(0,4,10):
        for c0 in (0,-.8):
            print(r,e,c0,' | '.join('%s p=%.3f W1b %.4f UQ %.4f'%(c['method'],c['p_on'],c['loss']['W1b20']['mean'],c['loss']['UQWSym20']['mean']) for c in f(group='G1',res=r,eta=e,colour=c0) if c['method'] in('Always-OFF','R1@t_nom','R1@t_cal','R1_Always-ON','R2_Hausman','Oracle')))
print('\n-- eta=4 R1@t_cal delta vs OFF')
for c in f(group='G1',eta=4,method='R1@t_cal'): print(c['res'],c['colour'],'p',c['p_on'],{o:(round(v['delta'],4),[round(z,4) for z in v['delta_ci']],round(v['delta']/v['L_off'],3)) for o,v in c['loss'].items()})
print('\n-- G6 R1@t_cal');
for c in f(group='G6',method='R1@t_cal'): print(c['res'],'white' if c['whitened'] else 'raw','snr',c['snr_db'],'eta',c['eta'],'c',c['colour'],'mean %.2f sd %.2f p %.3f'%(c['mean'],c['sd'],c['p_on']),'dL/L',None if not c['eta'] else round(c['loss']['UQWSym20']['delta']/c['loss']['UQWSym20']['L_off'],3))
print('\n-- G4 R1 eta 0/10')
for r in('res1','res2'):
  for r0 in(-1,-.5,.5):
    for p in('sin','tan'):
      print(r,r0,p,' '.join('(%g,%g) m0=%.2f[%.2f] sd %.1f p0=%.3f p10=%.3f;'%(a['AB']['gamma'],a['AB']['rho'],a['mean'],a['closed_form']['bias'],a['sd'],a['p_on'],b['p_on']) for a,b in zip(f(group='G4',res=r,eta=0,AB_rho0=r0,AB_psi=p),f(group='G4',res=r,eta=10,AB_rho0=r0,AB_psi=p))),'gcrit',f(group='G4',res=r,eta=0,AB_rho0=r0,AB_psi=p)[0]['closed_form'])
print('\n-- G5,G7,G8 R1@t_cal fails vs A thresholds (descriptive)')
for g in('G5','G7','G8'):
    for c in f(group=g,method='R1@t_cal'):
        if c['eta'] in(0,10) and c['colour'] in(0,-.8): print(g,c['window_set'],c['res'],c['eta'],c['colour'],'mean %.2f sd %.2f p %.3f'%(c['mean'],c['sd'],c['p_on']))
