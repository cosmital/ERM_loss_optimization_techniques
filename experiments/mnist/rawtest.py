from forward import *
def trial(job):
    m,q,rep=job
    X,_=pilot_features('Threshold',784,0,0,rep)
    model=Predictor(X[:m],q,'emp')
    ns=[384,512,768,1024,1280,1536,1792,2048,2560,3072,4096,6144]
    lams=[.3,.1,.05,.02,.005,.0001,.00001,.000001]
    out=path(model,ns,lams,k=128)
    return [dict(m=m,q=q,rep=rep,**r) for r in out]
if __name__=='__main__':
    t0=time.time()
    jobs=[(m,q,r) for r in range(6) for m,q in [(256,32),(384,48),(512,64),(512,48),(512,80),(768,80),(768,96)]]
    out=[]
    with Pool(7) as pool:
        for part in pool.imap_unordered(trial,jobs):
            out.extend(part)
            pd.DataFrame(out).to_csv('rawtest.csv',index=False)
            print(len(out),round(time.time()-t0,1),flush=True)
