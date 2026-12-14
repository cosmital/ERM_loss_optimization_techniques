"""A separate, controlled double descent study. Never used to fit the raw data curves."""
from study import *
from forward import Predictor,path
sizes=(64,96,128,192,256,320,384,512,768,1024,1152,1280,1408,1536,1792,2048,2560,3072,4096,6144)
penalties=(.0001,.000003)
cal=192
dim=16
p=512
sigma=.03
def sim(rep):
    a,b,c=split(rep)
    B=features(a[:cal],'Parity',dim)
    # One small sample. Grouped jackknife corrects leading plug-in bias.
    paths=[]
    for j in range(5):
        X=B if j==0 else np.delete(B,slice(48*(j-1),48*j),axis=0)
        model=Predictor(X,dim,'emp',p,sigma)
        pr=path(model,sizes,penalties,k=256)
        if not all('forecast' in r for r in pr):
            print([r for r in pr if 'forecast' not in r],flush=True)
            raise ValueError('incomplete calibration')
        paths.append({(r['n'],r['lam']):r['forecast'] for r in pr})
    # Signed iid normal features have exactly the same law as unsigned features times the sign.
    rng=np.random.default_rng([772818,rep])
    T=np.column_stack((features(b[:max(sizes)],'Parity',dim),sigma*rng.normal(size=(max(sizes),p))))
    out=[]; weights=[]
    for n in sizes:
        w=None
        for l in penalties:
            w=train(T[:n],l,w,tol=1e-9)
            u=T[:n]@w
            weights.append(w)
            vals=[s[n,l] for s in paths]
            out.append(dict(rep=rep,n=n,lam=l,forecast=4*vals[0]-3*np.mean(vals[1:]),plugin=vals[0],trainerr=np.mean(u<0),trainloss=ell(u).mean()))
    Z=np.column_stack((features(c,'Parity',dim),sigma*rng.normal(size=(len(c),p))))
    U=Z@np.array(weights).T
    for j,row in enumerate(out):
        row.update(risk=ell(U[:,j]).mean(),testerr=np.mean(U[:,j]<0))
    return out
if __name__=='__main__':
    import sys
    runner(sim,'controlled',int(sys.argv[1]) if len(sys.argv)>1 else 2)
