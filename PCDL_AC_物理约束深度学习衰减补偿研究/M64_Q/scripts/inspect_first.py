from analyze import *
d=read(61001)
for k in dict.fromkeys(r['arm'] for r in d):
    print(k,np.round([np.mean([float(r['snr']) for r in d if r['arm']==k and int(r['ms'])==ms]) for ms in [0,256,384]],4),round(max(float(r['bound']) for r in d if r['arm']==k),2))
