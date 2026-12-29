from common import *
def A(beta):return mat(t.tensor([beta],dtype=t.double,device=dev))[0]
from scipy.optimize import minimize_scalar
def estimate(y,freq,noise_db):
    # Zero mean independent reflectivities, unknown overall variance set by observed power.
    device=y.device
    times=t.arange(501,device=device,dtype=t.float64)*.002
    a=(np.pi*freq*(times[:,None]-times[None,:]))**2
    W=(1-2*a)*t.exp(-a)
    frac=1/(1+10**(noise_db/10))
    scale=y.square().mean()
    def loss(q):
        H=A(100/q)@W
        C=H@H.T
        C=C*((1-frac)*scale/C.diagonal().mean())
        C.diagonal().add_(frac*scale)
        L=t.linalg.cholesky(C)
        z=t.linalg.solve_triangular(L,y,upper=False)
        return float(2*L.diagonal().log().mean()+z.square().mean())
    qs=np.arange(20,151,5)
    scores=[loss(float(q)) for q in qs]
    j=int(np.argmin(scores))
    fit=minimize_scalar(loss,bounds=(qs[max(0,j-1)],qs[min(len(qs)-1,j+1)]),method='bounded',options={'xatol':.001})
    return fit.x, list(zip(qs,scores))

