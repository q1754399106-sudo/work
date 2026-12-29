import csv,statistics
rows=list(csv.DictReader(open('scores.csv',encoding='utf-8-sig')))
for s,h in [(61001,60),(61011,30),(61011,60)]:
    group=[r for r in rows if s<=int(r['seed'])<=s+2 and int(r['h'])==h]
    if not group:continue
    for seed in range(s,s+3):assert len({(r['init'],r['lat']) for r in group if int(r['seed'])==seed})==1
    print(s,h,'SNR amp E quiet OOB ratios')
    for a in sorted({r['arm'] for r in group}):
        def mean(k,arm):
            x=[float(r[k]) for r in group if r['arm']==arm]
            assert len(x)==3
            return statistics.mean(x)
        keys=['snr','amp','E','quiet','oob']
        print(a,*[round(mean(k,a),6) for k in keys],*[round(mean(k,a)/mean(k,'B4'),4) for k in keys[2:]])
