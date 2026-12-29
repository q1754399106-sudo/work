from benchmark import *
from infer import infer
torch.set_num_threads(1)
with OLD.open() as f:
    ref={(r['case'],r['noise'],int(r['tile'])):r for r in csv.DictReader(f)}
errors=[]
for key,y,t,op in sections():
    a=op[0]
    eta=1/torch.linalg.matrix_norm(a,2).square()
    z=y
    for j in range(31):
        if j in [0,6,30]:
            errors.append(abs(score(z,t)-float(ref[key]['input' if j==0 else 'phys'+str(j)])))
        z=z-eta*(a.T@(a@z-y))
print('checks',len(errors),'max dB difference',max(errors))
assert max(errors)<.0002
net=T90()
with torch.no_grad():
    data=torch.randn(129,137)
    op=operators(129,70,30)
    expected=net(*prepare(data/data.std(),op))*data.std()
    actual=infer(net,data.numpy(),np.linspace(70,30,129))
    torch.testing.assert_close(expected,torch.Tensor(actual),atol=2e-5,rtol=2e-5)
print('lateral tiling OK')
