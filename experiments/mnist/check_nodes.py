from forecast import *
def check(rep):
    early=pd.read_csv('forecasts.csv').query('rep==@rep')
    ca,_,_=split(rep)
    solver=Predictor(data(ca),rank,'adjust')
    high=path(solver,[768,1536,1920,4096,12288],[.3,.1,.005,.0001,.00001],k=384)
    for row in high:
        row['rep']=rep
        ref=early[(early.lam==row['lam']) & (early.n==row['n'])].iloc[0]
        row['deviation']=row['forecast']-ref.forecast
    return high
if __name__=='__main__':
    out=[]
    for rep in [1,2,3]:
        out+=check(rep)
    df=pd.DataFrame(out)
    print(df.groupby(['n','lam']).deviation.apply(lambda x:abs(x).max()).unstack())
    df.to_csv('quadrature.csv',index=False)
