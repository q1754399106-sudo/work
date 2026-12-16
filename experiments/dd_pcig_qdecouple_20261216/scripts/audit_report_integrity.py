"""Generate full tables from JSON, verify against seed-level arrays without recomputing images."""
import tier_a as t
import numpy as np
from scipy.stats import t as student
from scipy.optimize import brentq
import sys,json,itertools
from functools import lru_cache
import well_check as wc
OUT=t.OUT
RAW=OUT/'raw_results.json'
REPORT=t.ROOT/'03_EXECUTION_REPORT.md'
NPZ=OUT/'per_seed.npz'
M=['Always-OFF','B0_loc_θ0@t_nom','B0_loc_θ0@t_cal','Abl_DD_f','R1@t_nom','R1@t_cal','R1_Always-ON','Oracle','R2_Hausman']
MAIN=M[5]
Q=[2.5,16,50,84,97.5]
def quant(h): return dict(zip(map(str,Q),np.percentile(h,Q)))
def ci(x):
    w=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    return [x.mean()-w,x.mean()+w]
def wilson(b):
    p=b.mean(); n=len(b); z=1.959963984540054
    c=p+z*z/(2*n); d=z*np.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [(c-d)/(1+z*z/n),(c+d)/(1+z*z/n)]
@lru_cache(None)
def boot():
    # Common paired resamples over implementations.
    a=np.random.default_rng(490001).integers(0,1000,(2000,1000))
    return np.array([np.bincount(x,minlength=1000) for x in a],float)/1000
def pct(x): return np.quantile(x,[.025,.975])
def key(s):
    return tuple(s[k] for k in ['group','window_set','wavelet','whitened','snr_db','hmax','velocity','overburden','eta','colour'])+tuple(s['AB'].values())
IX={key(s):i for i,s in enumerate(t.CASES)}
CMP={i:j for j,i in enumerate(i for i,s in enumerate(t.CASES) if t.primary(s))}
def get(data,i,r,m):
    if m in (1,2,3,8):
        return data['comparators'][:,CMP[i],{1:0,2:0,3:1,8:2}[m],r].T
    if m in (0,7):
        return np.full(1000,t.CASES[i]['eta'] if m==7 else 0.),np.zeros(1000)
    return data['dd'][:,i,r].T
@lru_cache(None)
def paths(w,v): return t.axes(w,v)[1]
def pred(s,r):
    v=s['velocity']
    a=paths('wide',v)
    b=t.axes('wide',v,eta=s['eta']/1000,ov=s['overburden'])[1]
    return t.fits((-np.pi*t.FT[:,None]*b[:,None,:])[...,None],a,t.FT)[r,0]
@lru_cache(None)
def analytic(r,rho,psi,gm):
    angle=np.sin(t.TH)**2 if psi=='sin' else np.tan(t.TH)**2
    x=t.design(t.AX['wide'],t.FT)[r]
    def bias(g):
        return 1000*(x*np.log(abs(1+rho*(t.FT[:,None]/18)**g*angle))).sum()/(x*x).sum()
    def root(sign):
        def b(g): return abs(bias(sign*g))-1.667
        for hi in np.arange(.01,5.01,.01):
            if b(hi)>=0: return brentq(b,0,hi)
        return None
    return dict(bias=bias(gm),abs_gamma_minus=root(-1),abs_gamma_plus=root(1))
def losses(av,e,use):
    result={}
    v,ind=np.unique(np.concatenate(([0.,e],use)),return_inverse=True)
    for op in t.OPS:
        z=t.loss(av,e,v,op)[ind]
        off,oracle=z[:2]; loss=z[2:]
        result[op]=dict(L_off=off,mean=loss.mean(),delta=loss.mean()-off,delta_ci=ci(loss-off),oracle=oracle)
    return result
def cells(data,fr):
    rows=[]
    for i,s in enumerate(t.CASES):
        if i%20==0: print('summary',i,flush=True)
        w=s['window_set']; e=s['eta']; g=s['group']; c=s['colour']
        for r,res in enumerate(t.R):
            av=paths(w,s['velocity'])[r,0]
            for m in (range(len(M)) if t.primary(s) else [5]):
                h,se=get(data,i,r,m)
                th=fr['t_cal' if m==5 else 't_cal_loc'][w][res] if m in (2,5) else t.TN
                b=t.gate(h,se,th)
                if m in (0,6,7): b=np.full(len(h),m!=0)
                use=np.clip(h,0,1000/30) if m==6 else np.where(b,h,0)
                row=dict(**s,method=M[m],res=res,n=len(h),mean=h.mean(),ci95=ci(h),sd=h.std(ddof=1),
                    jk_over_sd=se.mean()/h.std(ddof=1) if h.std(ddof=1)>0 else None,quantiles=quant(h),
                    p_on=b.mean(),p_on_wilson=wilson(b),color_shift_mean=None,color_suppression=None,
                    suppression_ci=None,response_mean=None,response_ci=None,loss=losses(av,e,use),eta_pred=None,paired_diff=None,
                    closed_form=None)
                if c:
                    j=IX[key(dict(s,colour=0))]
                    delta=h-get(data,j,r,m)[0]
                    den=abs(get(data,i,r,1)[0]-get(data,j,r,1)[0])
                    row.update(color_shift_mean=delta.mean(),color_suppression=1-abs(delta).mean()/den.mean(),
                               suppression_ci=pct(1-(boot()@abs(delta))/(boot()@den)))
                if e:
                    j=IX[key(dict(s,eta=0))]
                    z=(h-get(data,j,r,m)[0])/e
                    row.update(response_mean=z.mean(),response_ci=ci(z))
                if g in ['G2','G3']:
                    j=IX[key(dict(s,eta=0,overburden=False))] if g=='G2' else IX[key(dict(s,group='G1',hmax=400))]
                    row.update(eta_pred=pred(s,r) if g=='G2' else None,paired_diff=(h-get(data,j,r,m)[0]).mean())
                if g=='G4':
                    ab=s['AB']
                    row.update(closed_form=analytic(r,ab['rho0'],ab['psi'],ab['gamma']))
                rows.append(row)
    return rows
def perm(data):
    out=[]
    for j,e in enumerate([0,10]):
        for r,res in enumerate(t.R):
            u=data['rank'][:,j,r]
            out.append(dict(res=res,eta=e,rank_mean=u.mean(),quantiles=quant(u),p_le_005=np.mean(u<=.05),p_ge_095=np.mean(u>=.95)))
    return out
def gates(rows,well):
    result={}
    for r,res in enumerate(t.R):
        lookup={(key(c),c['method']):c for c in rows if c['res']==res}
        def cell(e=0,c=0,m=MAIN):
            return lookup[key(dict(t.CASES[0],eta=e,colour=c)),m]
        checks={}
        def add(id,limit,values,ok):
            checks[id]={'threshold':limit,'value':values,'pass':bool(ok)}
        z=cell(); sd=cell(m=M[2])['sd']
        add('A1','|μ|≤1, CI⊆±1.5, SD<loc',[z['mean'],z['ci95'],z['sd'],sd],
            abs(z['mean'])<=1 and max(map(abs,z['ci95']))<=1.5 and z['sd']<sd)
        v=[[c,cell(0,c)['color_suppression'],cell(0,c)['suppression_ci'][0],cell(0,c)['color_shift_mean']] for c in t.C[1:]]
        add('A2','S≥.85, lo≥.80, |δ|≤1.5',v,all(a>=.85 and b>=.8 and abs(d)<=1.5 for _,a,b,d in v))
        v=[[e,c,cell(e,c)['response_mean'],*cell(e,c)['response_ci']] for e in [4,10] for c in t.C[:2]]
        add('A3','μ∈[.85,1.15], CI⊆[.80,1.20]',v,all(.85<=u<=1.15 and l>=.8 and h<=1.2 for _,_,u,l,h in v))
        v=[[c,cell(0,c)['p_on'],cell(0,c)['p_on_wilson'][1],*[cell(0,c)['loss'][op]['delta'] for op in t.OPS[:2]]] for c in t.C]
        add('A4a','p≤.05, hi≤.085, ΔL≤.025',v,all(p<=.05 and h<=.085 and max(x,y)<=.025 for _,p,h,x,y in v))
        v=[[c,cell(10,c)['p_on'],cell(10,c)['p_on_wilson'][0]] for c in t.C[:2]]
        add('A4b','p≥.50, lo≥.44',v,all(p>=.5 and l>=.44 for _,p,l in v))
        v=[]
        for c,op in itertools.product(t.C[:2],t.OPS[:2]):
            a=cell(10,c)['loss'][op]
            v.append([c,op,a['delta'],a['L_off'],a['delta_ci'][1]])
        add('A4c','ΔL≤−.15 Loff, hi<0',v,all(d<=-.15*l and h<0 for _,_,d,l,h in v))
        rows0=[x for x in rows if x['method']==MAIN and x['res']==res]
        v=[[x['velocity'],x['eta'],x['paired_diff'],x['eta_pred']] for x in rows0 if x['group']=='G2' and x['overburden']]
        add('A5a','|配对均差−预测|≤.5',v,len(v)==5 and all(abs(a-b)<=.5 for _,_,a,b in v))
        v=[[x['AB']['rho0'],x['AB']['psi'],x['mean']] for x in rows0 if x['group']=='G4' and not x['eta'] and abs(x['AB']['rho0'])==.5 and x['AB']['rho']==1 and not x['AB']['gamma']]
        add('A5b','|μ|≤1',v,len(v)==4 and all(abs(u)<=1 for _,_,u in v))
        v=[[x['hmax'],x['paired_diff']] for x in rows0 if x['group']=='G3']
        add('A5c','|配对均差|≤1',v,len(v)==2 and all(abs(u)<=1 for _,u in v))
        verdicts=[x['verdict'][r] for x in well.values()]
        status=verdicts[0] if len(set(verdicts))==1 else 'UNDET'
        checks['W']=dict(value=verdicts,threshold='两井同判，否则 UNDET',status=status)
        result[res]=checks
    return result

def clean(x): return json.loads(json.dumps(x,default=lambda a:a.tolist(),allow_nan=False))
def view(x):
    if x is None:return '—'
    if isinstance(x,float): return f'{x:.9g}'
    if isinstance(x,list): return '['+', '.join(map(view,x))+']'
    if isinstance(x,dict):return ' / '.join(f'{k}={view(v)}' for k,v in x.items())
    return str(x).replace('|','∣')
def table(cols,body):
    def row(vals): return '|'+'|'.join(map(view,vals))+'|'
    return [row(cols),row(['---']*len(cols)),*[row(vals) for vals in body],'']
def comparison(group):
    main=next(x for x in group if x['method']==MAIN)
    def stats(x):
        m={'绝对偏差':abs(x['mean']-x['eta']),'SD':x['sd'],'开启率':(-1 if x['eta'] else 1)*x['p_on']}
        for op,l in x['loss'].items(): m[op]=l['mean']
        if x['color_shift_mean'] is not None: m['绝对颜色位移']=abs(x['color_shift_mean']);m['去色率']=-x['color_suppression']
        if x['response_mean'] is not None:m['响应偏差']=abs(x['response_mean']-1)
        return m
    ref=stats(main)
    notes=[]
    for x in group:
        if x is main: continue
        ahead=[]
        for k,z in stats(x).items():
            delta=ref[k]-z
            tie=(k=='开启率' and delta<.03) or (k in t.OPS and delta<.02*x['loss'][k]['L_off'])
            if delta>0: ahead.append(k+('（持平）' if tie else ''))
        if ahead: notes.append(x['method']+' '+'、'.join(ahead))
    return '反超主推 / 恶化项核查　'+('；'.join(notes) if notes else ('无' if len(group)>1 else '本格仅预登记 R1，未作横比'))
def verdict(g):
    if not all(x['pass'] for k,x in g.items() if k!='W'): return 'A FAIL，该窗止损'
    return dict(FAIL='A PASS，理想可分离前提下成立，现有两井不支持该前提。该窗止损',UNDET='A PASS，W UNDET，交 PI，B 级保持锁定',PASS='A 与 W 通过，可申请 B 级规格，仍锁定')[g['W']['status']]
def render(raw,verified):
    rows=raw['cells']
    meta=raw['meta']
    gates=raw['gates']
    status=[('PASS','共用','S0','S1–S5','全部通过')]
    for r,g in gates.items():
        for k,v in g.items():
            status.append((v['status'] if k=='W' else ('PASS' if v['pass'] else 'FAIL'),r,k,v['value'],v['threshold']))
    status.sort(key=lambda x:['FAIL','UNDET','PASS'].index(x[0]))
    fail,undet,passed=[sum(x[0]==q for x in status) for q in ['FAIL','UNDET','PASS']]
    def group1(r,e,c):
        return [x for x in rows if x['group']=='G1' and x['res']==r and x['eta']==e and x['colour']==c]
    def summary(r):
        group=group1(r,10,0)
        loss=lambda x:x['loss']['UQWSym20']['mean']
        return f"{loss(group[5]):.4f}/{min(loss(x) for x in group if x['method'] not in [MAIN,'Oracle']):.4f}"
    lines=['# '+('[存在未过门控/待解缺陷] ' if fail+undet else '')+'[PENDING_POST_AUDIT] DD-PCIG 1D A 级与测井检查 W','',
        '## 手机 5 行速览','',f'- PASS {passed}，FAIL {fail}，UNDET {undet}（含共用 S0）',
        f'- UQ损失主/强基线 {summary("res1")}、{summary("res2")}',
        '- 存在反超或恶化项，逐格列明',
        '- S0 修复后通过，接线和三类对照见正文',
        '- 首轮实现缺陷已修复，冻结门槛未变','',
        '## 0 预登记门控裁决','',*table(['状态','窗','ID','数值','条件'],status)]
    if fail+undet==0: lines+=['无未过项。','']
    lines+=['数值顺序：A1 均值、区间、SD、局部 SD。A2 颜色、去色率、下界、位移。A3 真值、颜色、响应、上下界。A4a 颜色、误开、上界、两种损失增量。A4b 颜色、开启、下界。A4c 颜色、算子、增量、OFF、上界。A5a 速度、真值、配对均差、预测。A5b 系数、角函数、均值。A5c 孔径、配对均差。W 按 F-11 A、F-1 A 排列。','']
    for r,g in gates.items():lines+=[f'**{r}**　{verdict(g)}。W {g["W"]["status"]}。','']
    lines+=['两窗分别判定，有两次机会。若仅 res2 通过，结论只限长走时区间。速览取 G1 η=10、c=0 的 UQWSym20 均值，对比排除 Oracle 后的最小基线值。','',
        '## 1 复现环境、运行命令与偏离','',
        '实现缺陷：首轮错误地将正 p 的角度权重翻倍，遗漏负 p 的不同孔径权重。S5 超差后停止。PI 授权修复并按原门槛放行，恢复 201 个有符号点，原种子重跑 S1–S5。旧结果存 results/selfcheck/failed。未更改评判条件。PI 确认采用 v2 第 212 行的两组附加窗及 η=0 的 A2，延后校准和实井加载核查。本机文件按哈希匹配。','',
        '单进程，最多三个种子工作线程，BLAS 单线程。区间为均值双侧 t 区间，开启率用 Wilson，去色用配对百分位自助 2000 次。刀切 SE 均值除以跨实现 SD。固定 f 与融合对照使用名义门控，融合权重固定后刀切。估计量统计按原始读数，损失按实际门控输入，Always-ON 截幅。G9 上尾位次含本身并除以 720。','',
        '~~~json',json.dumps(meta,indent=2,ensure_ascii=False),'~~~','',
        '校准参数及集合差异数（四种颜色汇总）','',view(raw['freeze']),'',
        '## 2 接线与算子激活','',
        *table(['模块','文件及行','开','关','差值','状态'],[[x['module'],x['file']+':'+str(x['line']),x['on'],x['off'],x['diff'],'ACTIVE' if np.any(x['diff']) else 'INACTIVE'] for x in raw['wiring']]),
        '差值按 res1、res2 排列。校准按同一组 DEV 样本统计差异，单粒见核查行。','',
        '## 3 全量结果主表','',
        '单位为 1000/Q。分位顺序为 2.5、16、50、84、97.5。损失逐算子依次给出 OFF、均值、差值、差值区间、Oracle。— 表示不适用。按偏差绝对值、离散度、颜色残差、响应偏离 1、损失从小到大比较，去色率从大到小比较。零真值看误开率，其余看开启率，差距小于 0.03 或相对 OFF 的损失差小于 0.02 记持平。固定输出也列出，不能据单项排名推断实用性。','']
    cols=['method','n','mean','ci95','sd','jk_over_sd','quantiles','p_on','p_on_wilson','color_shift_mean','color_suppression','suppression_ci','response_mean','response_ci','eta_pred','paired_diff','closed_form']
    for i,(_,it) in enumerate(itertools.groupby(rows,lambda x:(key(x),x['res']))):
        group=list(it); z=group[0]
        lines+=[f"### {i+1}　"+view({k:z[k] for k in list(t.CASES[0])+['res']}),'',
           *table(cols+t.OPS,[[x[k] for k in cols]+[x['loss'][op] for op in t.OPS] for x in group]),comparison(group),'']
    lines+=['## 4 阶梯边际归因','',
        '首步同时改变角度和差分，无法严格单变量归因。逐级原值、增量和占总变化的比例以 B0 校准、Abl、R1 校准排序。','']
    steps=[]
    for r,e,c in itertools.product(t.R,[0,4,10],t.C):
        q=group1(r,e,c)
        for k in ['sd','color_shift_mean',*t.OPS]:
            z=[q[i]['loss'][k]['mean'] if k in t.OPS else q[i][k] for i in [2,3,5]]
            if z[0] is None:continue
            delta=np.diff(z)
            steps.append([r,e,c,k,z,delta.tolist(),(delta/(z[2]-z[0])).tolist() if z[2]!=z[0] else None])
    lines+=table(['窗','η','c','指标','三级','增量','占比'],steps)
    lines+=['## 5 三类对照及异常','',*table(['自检','最大差','容差','通过'],[[k,x['value'],x['tol'],x['pass']] for k,x in raw['selftests'].items()]),
        '合成真值由 S2、A3 检验。零效应见 A1、A4a、G2 和 G9。退化极限见 S1、S3、S4。G9 在零效应下可能呈 U 形，不能作显著性证据。','',
        *table(['窗','η','上尾均值','分位','≤.05','≥.95'],[list(x.values()) for x in raw['perm']]),
        'G6 信噪比定义在 f–p 域，不能等同炮集。以下列出 η=10、c=0、白化条件的噪声响应。未做去偏，出现变号或退化时其具体贡献尚未查明。','',
        *table(['窗','dB（空为无噪）','均值','SD','开启率'],[[x['res'],x['snr_db'],x['mean'],x['sd'],x['p_on']] for x in rows if x['group']=='G6' and x['eta']==10 and not x['colour'] and x['whitened'] and x['method']==MAIN]),
        '反超主推 / 恶化项核查　同格方法横比见第 3 节，负读数保留。','',
        '### W 两井结果','',
        '各窗顺序为 res1、res2。相关系数顺序为 Vp–Vs、Vp–ρ、Vs–ρ。缺失比例包括原始缺测和筛除，按可用段样点计。每段以首点为时间起点，按 2 ms 分箱，末个非空箱保留。上下半段斜率差不能代表锚点与目标窗的颜色差。','']
    for name,w in raw['well'].items():
        lines+=[f'#### {name}','',*table(['字段','值'],list(w.items()))]
    lines+=['## 6 优势、限制与代价','',
        'G1 用同粒对照量化颜色抑制及其离散度代价，收益须与误开和开启率一起看。A 级通过本身不能说明实用性。B0_loc_h0 在 1D 简化模型零衰减下偏差约 +5 至 +23，响应 0.25–0.59，偏离先前 2D 读数。依 F6 将其与 B0_mono 留到 2D，未验证相对生产读法的优越性。','',
        '结论仅限约 600 m 层段、1D 一次散射和 38° 满覆盖。理论桥来自 Claude 参与的工作，不完全独立。两井同油田同井场，F-11 A 大斜度可能引入各向异性。横向连续性更强时离散度可能更大，模拟开启率可能偏乐观。W 失败仅表明所用两井不支持可分离前提。无法排除深浅颜色差风险。未验证 2D/3D、弹性多次波或实测地震表现。','',
        '## 7 六项核查','']
    lines+=['- ['+('x' if verified else ' ')+'] '+a for a in ['未过项置顶或明确无未过','逐粒数据与全表行列一致且无非有限值','逐格列出反超和恶化项','逐项标明接线及差值，零差不作生效声明','三类对照保留','无夸大措辞及未标记补充']]
    lines+=['','## 9 过程区回执','',f"代码 {meta['code_commit']}，DEV {meta['dev_commit']}。结果提交自身的 SHA、零删除与远端核验见提交后的独立回执。路径 experiments/dd_pcig_qdecouple_20261216/。",'',
       '## 下一棒','', '新对话首行 `[MODE: POST_AUDIT]`，将冻结规格和 SHA、两版自检、源码、JSON、NPZ、报告及审计日志交给 Claude。','']
    return '\n'.join(lines)

def save():
    fr=t.read(t.FREEZE)
    pre=t.read(t.PRE)
    data={}
    for k in ['dev','confirm','well']:
        with np.load(t.TMP/(k+'.npz')) as ar: data.update(dict(ar))
    np.savez_compressed(NPZ,**data)
    wells=t.read(t.TMP/'wells.json')
    wire=pre['wiring']+wells['wiring']
    for w,methods in fr['diff_count'].items():
        for k,x in methods.items():
            wire.append(t.wiring(w+' '+k+' DEV',t.gate,'h>t*s',x,[0,0]))
    samples=np.array([x[3:] for x in pre['selftests']['S5']['independent'][:4]]).reshape(2,2,2)
    tt=np.array(list(fr['t_cal']['wide'].values()))
    b=t.gate(samples[:,:,0],samples[:,:,1],tt)
    ref=t.gate(samples[:,:,0],samples[:,:,1],t.TN)
    wire.append(t.wiring('t_cal 300001',t.gate,'h>t*s',b.sum(0),ref.sum(0)))
    rows=cells(data,fr)
    meta=dict(spec_sha256=t.sha(t.SPEC),spec_commit=t.ANCHOR,code_commit=fr['code_commit'],
        dev_commit=t.git('rev-parse','HEAD'),bridge_theory_sha256=t.sha(t.BRIDGE),per_seed_sha256=t.sha(NPZ),
        per_seed_bytes=NPZ.stat().st_size,per_seed_path=str(NPZ),python=sys.version,numpy=np.__version__,
        start=pre['start'],end=t.now(),n_nonfinite=sum(int((~np.isfinite(a)).sum()) for a in data.values()),
        stages={k:t.read(t.TMP/(k+'_time.json')) for k in ['dev','confirm','well']},seeds=dict(selftest=[300001,300010],
        DEV=[310001,311000],CONFIRM=[410001,411000],noise=[420001,421000],B=[430001,431000],
        W=[[a+1,a+600] for a in [450000,460000,470000]],bootstrap=[490001,490011,490012]),
        commands=['cd scripts','& $py -u -c "import tier_a;tier_a.selftest()"','cd ..']+
        ['& $py -u scripts/tier_a.py '+m for m in ['dev','confirm','well']]+
        ['& $py -u scripts/audit_report_integrity.py generate','& $py -u scripts/audit_report_integrity.py audit'],
        env='DD_WORK on D drive, WELL_DIR read only, BLAS single thread, PYTHONDONTWRITEBYTECODE=1',
        per_seed_layout='case order=tier_a.specs(); dd [i,case,res,(estimate,se)]; comparators [i,primary_case,(loc,abl,R2),res,pair]; rank [i,eta,res]; wide/mid/std [i,c,method,res,pair]; h10 [i,well*204+setting,res,pair]; h0 [i,well,res,pair]')
    raw=dict(meta=meta,selftests=pre['selftests'],freeze=fr,cells=rows,perm=perm(data),well=wells['well'],
           gates=gates(rows,wells['well']),wiring=wire,post_hoc=[],first_failure=t.read(OUT/'selfcheck/failed/selftests.json'))
    t.dump(RAW,raw)
    REPORT.write_text(render(t.read(RAW),False),encoding='utf8')
def audit():
    raw=t.read(RAW)
    def same(a,b):assert clean(a)==clean(b)
    assert raw['meta']['per_seed_sha256']==t.sha(NPZ) and raw['meta']['n_nonfinite']==0
    with np.load(NPZ) as z: data=dict(z)
    assert all(np.isfinite(a).all() for a in data.values())
    assert data['dd'].shape==(1000,214,2,2) and data['comparators'].shape==(1000,84,3,2,2)
    assert data['rank'].shape==(1000,2,2)
    pre=t.read(t.PRE)
    same(pre['selftests'],raw['selftests'])
    for k,limit in zip(['S1','S2','S3','S4','S5'],[1e-12,1e-9,1e-12,1e-9,.01]):
        x=raw['selftests'][k]
        assert x['pass'] and x['value']<=limit==x['tol']
    assert max(abs(a[j]-b[j]) for a,b in zip(x['independent'],x['probe'],strict=True) for j in [3,4])==x['value']
    fr=t.read(t.FREEZE)
    same(fr,raw['freeze'])
    for k,v in t.thresholds(data).items(): same(fr[k],v)
    wells=raw['well']
    i=0
    for name,w in wells.items():
        if not w['segments']:
            assert w['verdict']==['UNDET']*2
            continue
        assert data['h10'].shape[0]==600
        h=data['h10'][:,204*i:204*(i+1)]
        b=(h[...,0]>1000/600)&(h[...,0]<1000/30)&(h[...,0]>h[...,1]*np.array(list(fr['t_cal']['wide'].values())))
        pro=b.mean(0)
        ciw=np.percentile(pro[1:201],[2.5,97.5],axis=0).T
        same(pro[0],w['p_on']);same(ciw,w['p_on_ci'])
        frac=sum(x['missing'] for x in w['segments'])/sum(x['n'] for x in w['segments'])
        same(frac,w['missing_frac'])
        same(['UNDET' if frac>.05 else 'PASS' if lo>=.5 else 'FAIL' if hi<.5 else 'UNDET' for lo,hi in ciw],w['verdict'])
        i+=1
    print('S0 DEV W verified')
    computed=cells(data,fr)
    assert len(computed)==1772
    same(computed,raw['cells']); same(perm(data),raw['perm'])
    same(gates(computed,wells),raw['gates'])
    current=REPORT.read_text(encoding='utf8')
    assert current in (render(raw,False),render(raw,True))
    assert current.count('反超主推 / 恶化项核查')==429
    assert not any(w in current for w in ['显著优于','全面','彻底','完胜','颠覆性','重大突破','完美解决','碾压','绝对第一','显著超越'])
    assert raw['post_hoc']==[]
    for x in raw['wiring']:
        assert (t.ROOT/x['file']).read_text(encoding='utf8').splitlines()[x['line']-1].strip()
        same(np.subtract(x['on'],x['off']),x['diff'])
    REPORT.write_text(render(raw,True),encoding='utf8')
    assert REPORT.read_text(encoding='utf8')==render(raw,True)
    print('PASS 214 cells x 2 windows, 1772 rows all columns, 4 permutation summaries, 428 method comparisons, A1-A5c + W, finite, report matched')
    print('sha256',t.sha(RAW),t.sha(REPORT),t.sha(NPZ))
if __name__=='__main__':
    {'generate':save,'audit':audit}[sys.argv[1]]()
