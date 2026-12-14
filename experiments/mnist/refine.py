from basics import *
def one(job):
    task,dim,p,gamma,rep=job
    X,Z=pilot_features(*job)
    rows=[]
    if p==0:
        sizes=[80,128,192,256,384,512,768,1024,1280,1536,1792,2048,2560,3072,4096,6144]
        grid=[.3,.1,.05,.02,.005,.00001,.000001]
    else:
        sizes=[64,96,128,192,256,320,384,512,768,1024,1280,1536,1792,2048,3072,4096,6144]
        grid=[.001,.0001,.00001,.000003]
    for n in sizes:
        w=None
        for l in grid:
            w=train(X[:n],l,w)
            t=Z@w
            rows.append(dict(task=task,dim=dim,p=p,gamma=gamma,rep=rep,n=n,lam=l,risk=ell(t).mean(),testerr=(t<0).mean(),norm=np.linalg.norm(w)))
    return rows
if __name__=='__main__':
    tic=time.time()
    jobs=[('Parity',dim,512,g,rep) for rep in range(4) for dim,g in [(16,.03),(49,.06),(49,.095)]]+[('Threshold',784,0,0,rep) for rep in range(6)]
    out=[]
    with Pool(7) as pool:
        for rows in pool.imap_unordered(one,jobs):
            out.extend(rows)
            print(len(out),round(time.time()-tic,1),flush=True)
            pd.DataFrame(out).to_csv('refine.csv',index=False)
