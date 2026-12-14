from basics import *
import match
def probe(job):
    m,lam=job
    X,_=pilot_features('Threshold',784,0,0)
    model=match.Path(X[:m],X[m:m+m//2])
    rows=[]
    for n in [int(m*1.5),m*2,m*4,m*8,m*16]:
        try:
            info,w,par=model.logistic(lam,n)
            rows.append([m,lam,n,info['forecast'],info['d'],info['c'],info['upper_bound'],'ok'])
        except Exception as err:rows.append([m,lam,n,0,0,0,0,str(err)[:22]])
    return rows
if __name__=='__main__':
    jobs=[(m,lam) for m in [128,192,256,320,384,512] for lam in [.025,.05,.075,.1,.15,.2,.3,.5]]
    with Pool(6) as pool:out=sum(pool.map(probe,jobs),[])
    df=pd.DataFrame(out,columns=['m','lam','n','forecast','d','c','bound','msg'])
    df.to_csv('check_direct.csv',index=False)
    print(df[df.msg=='ok'].groupby(['m','lam']).forecast.agg(['count','min','max']).to_string())
