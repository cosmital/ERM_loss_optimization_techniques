from basics import *
m=640
rank=64
ns=(768,1024,1280,1536,1664,1792,1920,2048,2304,2560,3072,4096,6144,8192,12288)
smaller=(64,96,128,192,256,384,512,640)
lams=(.3,.1,.05,.02,.01,.005,.002,.0005,.0001,.00001)
reps=list(range(1,25))
def split(rep):
    pool=np.random.default_rng(753132).permutation(60000)[14336:]
    perm=np.random.default_rng([728043,rep]).permutation(pool)
    return perm[:m],perm[m:m+max(ns)],perm[m+max(ns):]
def data(ids):return features(ids,'Threshold',784)
def runner(fn,filename,nworkers):
    images('train')
    tic=time.time()
    path=Path(filename+'.csv')
    out=[]
    if path.exists():out=pd.read_csv(path,float_precision='round_trip').to_dict('records')
    done={r['rep'] for r in out}
    with Pool(nworkers) as pool:
        for part in pool.imap_unordered(fn,[r for r in reps if r not in done]):
            out.extend(part)
            print(len(out),part[0]['rep'],round(time.time()-tic,1),flush=True)
            pd.DataFrame(out).sort_values(['rep','n','lam']).to_csv(filename+'.temp',index=False)
            Path(filename+'.temp').replace(path)
