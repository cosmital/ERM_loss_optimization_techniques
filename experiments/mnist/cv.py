from study import *
def cv(rep):
    ca,_,_=split(rep)
    X=data(ca)
    loss=np.zeros(len(lams))
    for j in range(5):
        ix=np.roll(np.arange(m),128*j)
        tr=X[ix[:512]];va=X[ix[512:]]
        w=None
        for i,l in enumerate(lams):
            w=train(tr,l,w,tol=1e-9)
            loss[i]+=ell(va@w).mean()/5
    return [dict(rep=rep,n=512,lam=l,cv=v) for l,v in zip(lams,loss)]
if __name__=='__main__':
    import sys
    runner(cv,'cv',int(sys.argv[1]) if len(sys.argv)>1 else 1)
