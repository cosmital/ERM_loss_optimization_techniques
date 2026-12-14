from basics import *
def one(job):
    task,dim,p,gamma=job
    X,Z=pilot_features(*job)
    rows=[]
    for n in [32,64,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192]:
        w=None
        for l in [1.,.1,.02,.003,.0001,.000001]:
            w=train(X[:n],l,w)
            t=Z@w
            rows.append(dict(task=task,dim=dim,p=p,gamma=gamma,n=n,lam=l,risk=ell(t).mean(),testerr=(t<0).mean(),norm=np.linalg.norm(w)))
    print(job,round(time.time()-tic,1),flush=True)
    return rows
if __name__=='__main__':
    tic=time.time()
    jobs=[(t,dim,p,g) for dim,p,g in [(49,384,1.),(49,384,.35),(16,512,.2),(49,384,.1),(196,0,0),(784,0,0)] for t in ['Parity','Threshold']]
    out=[]
    with Pool(7) as pool:
        for rows in pool.imap_unordered(one,jobs):
            out.extend(rows)
            pd.DataFrame(out).to_csv('pilot.csv',index=False)
