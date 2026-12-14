"""Post-hoc sensitivity check. No test data enter the penalty rule."""
from study import *
def scaling(cho,tgt):
    rows=[]
    for row in cho.itertuples():
        n=row.n
        proposal=row.cv_lambda*512/n
        grid=np.asarray(lams)
        scaled=grid[np.argmin(abs(np.log(grid/proposal)))]
        test=tgt[(tgt.n==n)&(tgt.rep==row.rep)&(tgt.lam==scaled)].risk.iloc[0]
        rows.append(dict(rep=row.rep,n=n,scaled_lambda=scaled,scaled_risk=test,scaled_excess=test-row.best_risk))
    return pd.DataFrame(rows)
if __name__=='__main__':
    s=scaling(pd.read_csv('choices.csv'),pd.read_csv('observed.csv'))
    s.to_csv('scaled.csv',index=False)
    print(s.groupby('n').scaled_excess.mean().round(6))
