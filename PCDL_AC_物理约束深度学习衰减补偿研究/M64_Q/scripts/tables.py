from analyze import *
def show(rows,metrics):
    keys=list(rows[0])
    def line(v):return '|'+'|'.join(v)+'|'
    def fmt(x):
        try:return str(round(float(x),6))
        except ValueError:return x
    print(line(keys));print(line(['---']*len(keys)))
    for r in rows:print(line(['—' if r['arm']=='raw' and k in ['misfit','residual','beta','bound'] else fmt(r[k]) for k in keys]))
    p=next(r for r in rows if r['arm']=='pred')
    print('\n**反超主推 / 恶化项核查**　')
    for k,w in metrics.items():
        a=[r['arm'] for r in rows if w*(float(r[k])-float(p[k]))>1e-7 and not (r['arm']=='raw' and k in ['beta','misfit','residual'])]
        if a:print('- '+k+' 优于 pred 的有 '+'、'.join(a))
    print()
print('# M6.4 全量主表\n\n反超按均值比较，不代表区间排除零。真值诊断臂不可部署。变化量、矩阵界、时延和谱指标仅作描述。\n')
for g in groups:
    print('##',g,'\n')
    rows=[r for r in read('means') if r['group']==g]
    show(rows,dict(snr=1,phase=-1,noise=-1,deep=1,cleanSNR=1,beta=-1,misfit=-1,residual=-1))
    sn={r['arm']:float(r['snr']) for r in rows}
    for path in [['raw','constant','q60','pred'],['pred','trueQ','both','full','noNoise']]:
        v=np.diff([sn[k] for k in path])
        print(' → '.join(path),' 的分步增量（dB）',np.round(v,6),'，占净增量百分比',np.round(v/v.sum()*100,2) if abs(v.sum())>1e-5 else '净差过小','\n')
    print('全因子 Shapley 分摊（dB）')
    for r in read('paired'):
        if r['group']==g and r['metric']=='snr' and 'Shapley' in r['contrast']:
            print('-',r['contrast'],round(float(r['mean']),6),'，占全物理净变化',round(100*float(r['mean'])/(sn['full']-sn['pred']),2),'%')
    print()
for s in range(61001,61004):
    print('## F11',s,'\n')
    show([r for r in read('field') if int(r['seed'])==s],dict(well_L0=1,well_max_r=1,noise_proxy=-1,lat_coh_deep=1))

