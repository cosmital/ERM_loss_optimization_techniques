import os
for var in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[var]='1'
from mnist import images
import numpy as np,pandas as pd
from scipy.linalg import cho_factor,cho_solve
from scipy.linalg.blas import dsyrk
from scipy.special import expit
from multiprocessing import Pool
from pathlib import Path
import time
def ell(u):
    return np.logaddexp(0.,-u)-np.log(2.)
def features(ids,task,dim):
    X,y=images('train')
    x=X[ids].astype(float)
    if dim<784:
        side=int(np.sqrt(dim))
        x=x.reshape(-1,side,28//side,side,28//side).mean((2,4)).reshape(-1,dim)
    x*=np.sqrt(dim)/np.linalg.norm(x,axis=1)[:,None]
    y=y[ids].astype(int)
    lab=np.where(y%2==1 if task=='Parity' else y>=5,1.,-1.)
    return np.ascontiguousarray(x*lab[:,None])
def train(X,lam,w=None,tol=1.e-8):
    n,p=X.shape
    if w is None:w=np.zeros(p)
    else:w=w.copy()
    for i in range(60):
        u=X@w
        v=expit(-u)
        G=lam*w-X.T@v/n
        norm=np.linalg.norm(G)
        if norm<tol:break
        rh=np.sqrt(v*(1-v)/n)
        A=X*rh[:,None]
        if n<p:
            H=dsyrk(1.,A.T,trans=1)
            H[np.diag_indices(n)]+=lam
            z=(G-A.T@cho_solve(cho_factor(H,overwrite_a=True,check_finite=False),A@G,check_finite=False))/lam
        else:
            H=dsyrk(1.,A.T)
            H[np.diag_indices(p)]+=lam
            z=cho_solve(cho_factor(H,overwrite_a=True,check_finite=False),G,check_finite=False)
        value=ell(u).mean()+lam/2*(w@w)
        step=1.
        uu=X@z
        for _ in range(40):
            a=w-step*z
            if ell(u-step*uu).mean()+lam/2*(a@a)<=value-1e-4*step*(G@z)+1e-15:break
            step*=.5
        w=a
    assert norm<tol,(n,p,lam,norm)
    return w
def pilot_features(task,dim,p,gamma,rep=0):
    # Pilot pool disjoint from calibration, training, and test in the final experiments.
    ids=np.random.default_rng(753132).permutation(60000)[:14336]
    ids=np.random.default_rng(5535+rep).permutation(ids)
    X=features(ids,task,dim)
    if p:
        noise=np.random.default_rng(745+rep).normal(size=(len(ids),p))
        X=np.column_stack((X,noise*gamma))
    return X[:10240],X[10240:]
