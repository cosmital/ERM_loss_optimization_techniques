from study import *
import match
def original(rep):
    X=data(split(rep)[0]); out=[]
    for f in range(5):
        o=np.roll(np.arange(m),128*f)
        model=match.Path(X[o[:512]],X[o[512:]])
        for lam in [.1,.005,.00001]:
            par=w=None
            for n in [768,1024,1536,2048,3072,4096,6144,8192,12288]:
                try:
                    info,w,par=model.logistic(lam,n,True,w,par)
                    row=dict(rep=rep,lam=lam,n=n,fold=f+1,status='ok',**info)
                except Exception as exc:
                    par=w=None
                    row=dict(rep=rep,lam=lam,n=n,fold=f+1,status=str(exc))
                out.append(row)
    return out
if __name__=='__main__':
    import sys
    runner(original,'original',int(sys.argv[1]) if len(sys.argv)>1 else 3)
