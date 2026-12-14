"""Risk transfer for binary ridge. Functions operate on signed feature rows y*x."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
from scipy.linalg import cho_factor,cho_solve,eigh
from scipy.optimize import brentq,root
from scipy.special import expit
from functools import lru_cache
def ell(u):
    return np.logaddexp(0.,-u)-np.log(2.)
def char(w,k):
    # At u=w+k*ell'(w) compute g(u),g'(u),g''(u),g'''(u)
    p=expit(-w)
    j=p*expit(w); j3=j*(2*p-1); j4=j*(1-6*j)
    b=1+k*j
    return -p,j/b,j3/b**3,j4/b**4-3*k*j3**2/b**5
def moreau(u,k):
    w=u+.5*k
    for i in range(55):
        p=expit(-w)
        res=w-u-k*p
        if np.max(abs(res))<1e-12:break
        w-=res/(1+k*p*(1-p))
    else: raise ValueError('Proximal iteration failed')
    return char(w,k)
def signed_gradient(s,c,t,d):
    # Solve s=u-c*(g(u)-d*g''(u)/2), where u=w+t*c*ell'(w).
    k=c*t
    w=s-(c-k)*expit(-s)
    left=s-c-1;right=s+k+1
    for i in range(55):
        f,g1,g2,g3=char(w,k)
        gc=f-.5*d*g2
        dif=w-s+k*f-c*gc
        if np.max(abs(dif))<2e-12:break
        dw=(1-c*(g1-.5*d*g3))/(1-k*g1)
        if dw.min()<=0:raise ValueError('Noninvertible calibration loss')
        left=np.where(dif<0,w,left);right=np.where(dif>=0,w,right)
        w=w-dif/dw
        w=np.where((w<left-1e-12)|(w>right+1e-12),(left+right)/2,w)
    else: raise ValueError('Inverse proximal iteration failed')
    return gc
def bound(c,t,d):
    # Globally valid for d>=0. j=ell'', 0<j<=1/4. 
    # g'''/g'=(1-6*j)/(1+k*j)^3-3*k*j*(1-4*j)/(1+k*j)^4.
    # This ratio is at most 1 and at least -1/2-81/256.
    return 1-d/2, c*(1+(.5+81/256)*d/2)/(4+c*t)
def fit(T,e,lam,c,t,d,initial=None):
    # T is the training design in its orthonormal principal axes.
    # Same fixed preconditioner as the reference solver, now diagonal.
    low,high=bound(c,t,d)
    if low<=0 or high>=1:raise ArithmeticError('Convexity certificate failed')
    L=(1+(.5+81/256)*d/2)/(4+c*t)/(1-high)
    Hinv=1/(lam+L*e)
    w=np.zeros(len(e)) if initial is None else initial.copy()
    for i in range(700):
        G=lam*w+T.T@signed_gradient(T@w,c,t,d)/len(T)
        norm=np.linalg.norm(G)
        if norm<1e-8:break
        w-=Hinv*G
    else: raise ValueError(('gradient residual',norm))
    return w,norm
class Path:
    def __init__(self,T,V):
        self.m=len(T)
        if self.m < T.shape[1]:
            e,Q=eigh(T@T.T/self.m)
            self.e=e.clip(min=0)
            sp=np.sqrt(self.e*self.m)
            self.T=Q*sp
            self.V=V@(T.T@Q/np.maximum(sp,1e-10))
        else:
            e,U=eigh(T.T@T/self.m)
            self.e=e.clip(min=0)
            self.T=T@U
            self.V=V@U
        self.v=np.mean(self.V**2,axis=0)
    def hq(self,r):
        e=self.e
        h=1-np.sum(e/(r+e))/self.m
        q=np.sum(self.v*e/(r+e)**2)/self.m
        return h,q
    def r_of_nu(self,lam,nu):
        # Same scalar equation divided by r in the full-row-rank case.
        if self.m<=len(self.e):
            return brentq(lambda r:nu-lam*np.mean(1/(r+self.e)),1.e-11,lam/nu+1.e-9,xtol=1e-14)
        return brentq(lambda r:nu*r-lam*self.hq(r)[0],1.e-13,lam/nu+1.e-9,xtol=1e-14)
    def logistic(self,lam,n,correct=True,initial=None,par=None):
        t=self.m/n
        warm=[initial]
        def ev(ab,final=False):
            nu=ab[0]
            d=ab[1] if correct else 0.
            if nu<=0 or d<0:raise ArithmeticError('Invalid iterate')
            r=self.r_of_nu(lam,nu)
            h,q=self.hq(r)
            D=q/(1+q)
            c=(1-h)/nu
            w,grad=fit(self.T,self.e,lam,c,t,d,warm[0]);warm[0]=w
            M=self.V@w
            g,g1,g2,g3=moreau(M,c*t)
            gc=g-.5*d*g2
            v= (g1-.5*d*g3).mean()
            var_c=D*np.mean(gc**2)/nu**2
            B=(g*g-d*(g1*g1+g*g2)).mean()
            var_n=t*D*B/nu**2
            rhs=[nu-v,d-var_c+var_n] if correct else [nu-v]
            if not final:return rhs
            if B<=0 or var_n<=0:raise ArithmeticError('invalid second moment')
            score=ell(M).mean()
            loss=score-.5*d*(expit(M)*expit(-M)).mean()
            return dict(forecast=loss,uncorrected=score,nu=nu,d=d,var_c=var_c,var_n=var_n,
                        c=c,h=h,q=q,r=r,grad=grad,residual=max(np.abs(rhs)),upper_bound=bound(c,t,d)[1]),w
        if par is None:par=[.18,.22] if correct else [.18]
        sol=root(ev,par,options={'eps':1.e-9,'xtol':1e-8})
        info,w=ev(sol.x,True)
        if info['residual']>1.e-6:raise ValueError(info)
        return info,w,sol.x
