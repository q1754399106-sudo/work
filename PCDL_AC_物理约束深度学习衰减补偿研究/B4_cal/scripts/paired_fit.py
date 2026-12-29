from cal import *
for r in csv.DictReader(open('paired.csv',encoding='utf-8-sig')):
    if r['seed']=='62001' and r['src']=='G':
        fit('G',r['k'],'fixed',init=float(r['estimate']))
