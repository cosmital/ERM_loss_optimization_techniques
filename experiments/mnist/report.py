"""Forecast accuracy and out-of-sample regularization selection."""
from study import *
def summarize(final=True):
    pred=pd.read_csv('forecasts.csv')
    tgt=pd.read_csv('observed.csv')
    cv=pd.read_csv('cv.csv')
    if final:
        assert len(pred)==len(reps)*len(ns)*len(lams)
        assert len(tgt)==len(reps)*(len(ns)*len(lams)+3*len(smaller))
        assert len(cv)==len(reps)*len(lams)
        assert pred.resid.max()<1.e-8 and tgt.grad.max()<1.e-9
        assert not (pred.isna().any().any() or tgt.isna().any().any())
        for rep in reps:
            ca,tr,te=split(rep)
            assert (len(ca),len(tr),len(te))==(640,12288,32736)
            pilot=np.random.default_rng(753132).permutation(60000)[:14336]
            assert np.array_equal(np.sort(np.r_[pilot,ca,tr,te]),np.arange(60000))
    common=tgt[tgt.n>m].merge(pred,on=['rep','n','lam'],validate='one_to_one').merge(cv.drop(columns=['n']),on=['rep','lam'],validate='many_to_one')
    if final:assert len(common)==len(pred)
    common['abserr']=(common.forecast-common.risk).abs()
    common['bias']=common.forecast-common.risk
    r=[]
    for (rep,n),sub in common.groupby(['rep','n']):
        f=sub.loc[sub.forecast.idxmin()]
        c=sub.loc[sub.cv.idxmin()]
        o=sub.loc[sub.risk.idxmin()]
        r.append(dict(rep=rep,n=n,pred_lambda=f.lam,cv_lambda=c.lam,best_lambda=o.lam,pred_risk=f.risk,cv_risk=c.risk,best_risk=o.risk,pred_excess=f.risk-o.risk,cv_excess=c.risk-o.risk,gain=c.risk-f.risk))
    r=pd.DataFrame(r)
    a=r.groupby('n').agg(pred_excess=('pred_excess','mean'),cv_excess=('cv_excess','mean'),gain=('gain','mean'),
      wins=('gain',lambda x:(x>0).sum()),ties=('gain',lambda x:(x==0).sum()),losses=('gain',lambda x:(x<0).sum()),
      median_pred_lam=('pred_lambda','median'),median_cv_lam=('cv_lambda','median'),median_best_lam=('best_lambda','median')).reset_index()
    agg=tgt.groupby(['n','lam']).agg(risk=('risk','mean'),risklo=('risk',lambda x:x.quantile(.10)),riskhi=('risk',lambda x:x.quantile(.90)),trainerr=('trainerr','mean'),testerr=('testerr','mean'),trainrisk=('trainrisk','mean')).reset_index()
    p=common.groupby(['n','lam']).agg(forecast=('forecast','mean'),lo=('forecast',lambda x:x.quantile(.1)),hi=('forecast',lambda x:x.quantile(.9)),mean_abs_error=('abserr','mean'),mean_bias=('bias','mean'),mean_kappa=('kappa','mean'),mean_alpha=('alpha','mean')).reset_index()
    curves=agg.merge(p,on=['n','lam'],how='left')
    if final:
        curves.to_csv('curves.csv',index=False)
        r.to_csv('choices.csv',index=False)
        a.to_csv('decision.csv',index=False)
        common.to_csv('comparison.csv',index=False)
    return curves,r,a
if __name__=='__main__':
    f,r,a=summarize()
    print(a.round(5).to_string(index=False))
    for l in [.005,.00001,.0001]:
        print(l)
        print(f[f.lam==l][['n','risk','forecast','lo','hi','trainerr','testerr','mean_abs_error']].round(5).to_string(index=False))
