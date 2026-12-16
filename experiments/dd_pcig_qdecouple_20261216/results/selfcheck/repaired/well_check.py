"""W only. No data loaded on import."""
import numpy as np
def load_matrix(sigma,k,disable_tan=False):
    val,vec=np.linalg.eigh(sigma)
    root=(vec*np.sqrt(np.maximum(val,0)))@vec.T
    return np.array([[.5,0,.5],[0,-4*k,-2*k],[0 if disable_tan else .5,0,0]])@root
def mix(bases,coeff):
    return coeff.reshape(-1,9)@bases.reshape(9,-1)
