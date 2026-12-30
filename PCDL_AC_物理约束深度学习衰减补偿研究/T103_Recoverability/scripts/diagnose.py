from data103 import *
import criterion as c
for name,i,y,t,d,q in cases():
    if name not in ['viking_ar','held_ar_0.65','held_ar_0.0','new_ar_0.5']:continue
    print(name,'rms',y.std(),np.std(y[350:]),flush=True)
    xx,diag=c.estimate(y)
    print(diag,'peak',np.argmax(np.sum(xx**2,axis=1)),flush=True)
    for window in [c.roll_on(np.arange(501),260,315)*(1-c.roll_on(np.arange(501),465,500))]:
        xx,diag=c.estimate(y*window[:,None])
        print('windowed',diag,'peak',np.argmax(np.sum(xx**2,axis=1)),flush=True)
    if name.startswith('new'):break
