from forward import *
def fly(job):
    task,dim,p,gamma,m,q,mode,rep=job
    X,Z=pilot_features(task,dim,0,0,rep)
    model=Predictor(X[:m],q,mode,p,gamma)
    if p==0:
        ns=[192,256,384,512,768,1024,1280,1536,1792,2048,2560,3072,4096,6144]
        lams=[.05,.005,.0001,.00001,.000001]
    else:
        ns=[64,96,128,192,256,320,384,512,768,1024,1280,1536,1792,2048,3072,4096,6144]
        lams=[.001,.0001,.00001,.000003]
    out=path(model,ns,lams)
    return [dict(task=task,dim=dim,p=p,gamma=gamma,m=m,q=q,mode=mode,rep=rep,**r) for r in out]
if __name__=='__main__':
    t0=time.time()
    jobs=[('Parity',dim,512,g,m,dim,'emp',rep) for dim,g in [(16,.03),(49,.06)] for m in [256,512] for rep in range(2)] + [('Threshold',784,0,0.,m,q,mode,0) for m in [512,768] for mode in ['emp','adjust'] for q in [32,64,96]]
    out=[]
    with Pool(7) as pool:
        for part in pool.imap_unordered(fly,jobs):
            out.extend(part)
            pd.DataFrame(out).to_csv('fly.csv',index=False)
            print(len(out),round(time.time()-t0,1),flush=True)
