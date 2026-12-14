from study import *
def observed(rep):
    _,tr,te=split(rep)
    X=data(tr)
    fits=[];out=[]
    for n in smaller+ns:
        w=None
        for l in lams if n in ns else (.005,.0001,.00001):
            w=train(X[:n],l,w,tol=1e-9)
            fits.append(w)
            u=X[:n]@w
            out.append(dict(rep=rep,n=n,lam=l,trainrisk=ell(u).mean(),trainerr=np.mean(u<0),norm=np.linalg.norm(w),grad=np.linalg.norm(l*w-X[:n].T@expit(-u)/n)))
    del X
    S=data(te)@np.array(fits).T
    for i,row in enumerate(out):
        row.update(risk=ell(S[:,i]).mean(),testerr=np.mean(S[:,i]<0))
    return out
if __name__=='__main__':
    import sys
    runner(observed,'observed',int(sys.argv[1]) if len(sys.argv)>1 else 4)
