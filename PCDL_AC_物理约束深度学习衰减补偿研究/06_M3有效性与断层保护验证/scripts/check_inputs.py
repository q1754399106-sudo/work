import os
os.environ['OPENBLAS_NUM_THREADS']='16'
from datasets import make_marmousi2_benchmark
import hashlib,numpy as np

historical={
    "20261224_15": "5a8f6a7cb79aa194ee05e17a15048198efea0f0f7bfb47752c0bbd384b5276eb",
    "20261225_15": "6337d76cd94a4ae0a06e1020714bfb6b39521665787280fa19fbf872ef9b0cc2",
    "20261226_15": "162ab8e2fd0c55728d8898244fbcc67048cb5239121b068992d6f5ccab0c5bbc",
    "20261224_5": "03a230c610a5d4fda71836bb5d71b961f5f3ac7e434e7a49e0c02918dcad5dee",
    "20261225_5": "b1218249e361c851e0aa608555b219dcd6541024830b83e372d71bf632c034b1",
    "20261226_5": "bdab4b2504b63cf99aef199875e98a8ef4a4e05337ff0f03333cfbe4aad90bbc"
}
if __name__=='__main__':
    for k,h in historical.items():
        seed,snr=map(int,k.split('_'))
        y=make_marmousi2_benchmark(q_const=50,snr_db=snr,seed=seed)['D_obs']
        actual=hashlib.sha256(np.ascontiguousarray(y,dtype=np.float64).tobytes()).hexdigest()
        print(k,actual,actual==h)
        assert actual==h
