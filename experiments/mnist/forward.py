"""Forward Gaussian smoothing in a restricted signal subspace."""
from basics import *
from scipy.special import ndtr, roots_legendre,roots_hermitenorm
from scipy.linalg import eigh
from scipy.optimize import brentq
from functools import lru_cache
@lru_cache(None)
def nodes(k):
    z,w=roots_legendre(k)
    a=(z+1)*np.pi/2
    u=np.sin(a/2)**2
    return np.log((1-u)/u),u,w*np.pi*np.sin(a)/4
@lru_cache(None)
def normnodes(k):
    z,w=roots_hermitenorm(k)
    return z,w/np.sqrt(2*np.pi)
class Predictor:
    def __init__(self,X,q=40,mode='adjust',extra=0,gamma=0):
        m,p=X.shape
        self.m=m
        if m<=p:
            e,U=eigh(X@X.T/m)
            e=e[::-1].clip(min=0)
            self.B=np.ascontiguousarray(U[:,::-1][:,:q]*np.sqrt(m*e[:q]))
        else:
            e,V=eigh(X.T@X/m)
            e=e[::-1].clip(min=0)
            self.B=np.ascontiguousarray(X@V[:,::-1][:,:q])
        self.e=e
        self.mode=mode
        self.extra=extra
        self.gamma=gamma
    def traces(self,r):
        e=self.e
        if self.mode=='adjust':
            def H(a):return 1.-(e/(e+a)).sum()/self.m
            if len(e)==self.m:
                a=brentq(lambda a:r*np.mean(1/(e+a))-1,1.e-14,r+1e-12,xtol=1e-15)
            else:a=brentq(lambda a:a-r*H(a),1.e-15,r+1e-10,xtol=1e-15)
            b=e/(e+a)
            t1=b.sum()
            z=(b*(1-b)).sum()
            t2=t1-z/(1-z/(self.m-t1))
        else:
            b=e/(e+r)
            t1=b.sum()
            t2=b@b
        v=self.gamma**2/(self.gamma**2+r)
        return t1+self.extra*v,t2+self.extra*v*v
    def solve(self,n,lam,initial=None,k=96):
        B=self.B;m,q=B.shape
        logit,t,W=nodes(k)
        def ev(par,jac=True):
            w=par[:q];a,nu=np.exp(par[q:])
            r=lam/nu
            t1,t2=self.traces(r)
            kap=t1/(n*nu)
            if not t2>0:raise ValueError('trace')
            S=B@w
            y=(logit-kap*t-S[:,None])/a
            P=ndtr(y)
            phi=np.exp(-.5*y*y)/np.sqrt(2*np.pi)
            g=P@W
            c=phi@W/a
            g2=P@(2*t*W)
            dmu=lam*w-B.T@g/m
            R=np.r_[dmu,np.log(nu/c.mean()),np.log(n*(a*nu)**2/(t2*g2.mean()))]
            if not jac:return R
            z0=phi*W/a
            z1=y*z0
            J=np.empty((q+2,q+2))
            J[:q,:q]=(B.T*c)@B/m+np.eye(q)*lam
            J[:q,q]=B.T@(z1.sum(1)*a)/m
            J[:q,q+1]=-B.T@(z0@t)/m*(t2/n/nu)
            J[q,:q]=-z1.sum(1)@B/(m*a*c.mean())
            J[q,q]=1.-(z1*y).sum()/(m*c.mean())
            J[q,q+1]=1+(z1@t).mean()*(t2/n/nu)/(a*c.mean())
            J[q+1,:q]=2*(z0@t)@B/(m*g2.mean())
            J[q+1,q]=2*a*(z1@t).mean()/g2.mean()+2.
            eps=1.e-5
            dt2=(self.traces(r*np.exp(-eps))[1]-self.traces(r*np.exp(eps))[1])/(2*eps)
            J[q+1,q+1]=2.-dt2/t2-2*(z0@(t*t)).mean()*(t2/n/nu)/g2.mean()
            return R,J
        if initial is None:
            a0=np.clip(np.sqrt(len(self.e)/n)*1.5,.28,10.)
            initial=np.r_[np.zeros(q),np.log([a0,.09])]
        par=initial.copy()
        for j in range(65):
            R,J=ev(par)
            er=np.linalg.norm(R)
            if er<1e-9:break
            delta=np.linalg.solve(J,R)
            l=min(1.,1.5/np.max(np.abs(delta[-2:])))
            for z in range(30):
                opt=par-delta*l
                try:ok=np.linalg.norm(ev(opt,False))<er*(1.-1e-4*l)
                except (ValueError,ArithmeticError):ok=False
                if ok:break
                l*=.5
            else:raise ValueError(('no progress',n,lam,er))
            par=opt
        if er>1.e-8:raise ValueError(('failed',n,lam,er))
        w=par[:q];a,nu=np.exp(par[q:])
        t1,t2=self.traces(lam/nu)
        U=B@w
        # Gaussian-integrated logistic loss via the positive-part identity.
        offset=logit-U[:,None]
        standardized=offset/a
        loss=((offset*ndtr(standardized)+a*np.exp(-.5*standardized**2)/np.sqrt(2*np.pi))@W).mean()-np.log(2)
        return dict(forecast=loss,alpha=a,nu=nu,kappa=t1/n/nu,t1=t1,t2=t2,it=j,resid=er),par
def path(model,ns,lams,k=96):
    out=[]
    warm=None
    for n in sorted(ns,reverse=True):
        init=warm
        for idx,lam in enumerate(sorted(lams,reverse=True)):
            try:info,init=model.solve(n,lam,init,k)
            except ValueError:
                try:info,init=model.solve(n,lam,None,k)
                except ValueError as err:
                    out.append(dict(n=n,lam=lam,reason=str(err)))
                    break
            if idx==0:warm=init.copy()
            out.append(dict(n=n,lam=lam,**info))
    return out
