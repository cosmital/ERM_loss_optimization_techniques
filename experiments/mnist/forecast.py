from study import *
from forward import Predictor,path
def forecast(rep,k=192):
    ca,_,_=split(rep)
    X=data(ca)
    model=Predictor(X,rank,'adjust')
    rows=path(model,ns,lams,k)
    for row in rows:
        row['rep']=rep
        if 'reason' in row:print('FAIL',rep,row,flush=True)
    return rows
if __name__=='__main__':
    import sys
    runner(forecast,'forecasts',int(sys.argv[1]) if len(sys.argv)>1 else 3)
