"""Check the experiment using upstream metrics and resample patients within folds."""
import argparse
import numpy as np
import pandas as pd
from run import CACHE,OUT,NAMES,PRED
from features import join_saved
from sklearn.metrics import average_precision_score
from diabetes_project.paper_comparison import top_fraction_metrics

def ranked(y,p):
    order=np.argsort(-p,kind='stable')
    end=np.r_[p[order][1:]!=p[order][:-1],True]
    return order, y[order], np.flatnonzero(end)
def weighted_ap(model,w):
    order,y,end=model
    weights=w[order]
    cum=np.cumsum(weights)[end]
    tp=np.cumsum(weights*y)[end]
    assert tp[-1]>0
    return np.dot(np.diff(tp,prepend=0),tp/np.maximum(cum,1))/tp[-1]

def audit(n=2000):
    join_saved(check_only=True)
    df=pd.read_csv(OUT/'fold_results.csv')
    assert set(df.experiment)==set(NAMES) and len(df)==35
    baseline=df.loc[df.experiment.eq('baseline')]
    np.testing.assert_allclose(baseline.ap,baseline.repo_baseline,atol=1e-12,rtol=0)
    ref,x,cat,choices=pd.read_pickle(CACHE/'base.pkl')
    assert x.shape==(99343,49) and ref.groupby('patient_nbr').Fold.nunique().max()==1
    assert not set(['encounter_id','patient_nbr','target','y_true','readmitted','Fold']).intersection(x.columns)
    assert all(choices.Depth==6) and all(choices.Trees==750)
    rng=np.random.default_rng(777+17000)
    observed=np.zeros((5,len(NAMES)))
    aps=np.zeros((n,len(NAMES)))
    for f,g in ref.groupby('Fold'):
        y=g.y_true.to_numpy(dtype=int)
        patients,idx=np.unique(g.patient_nbr.to_numpy(),return_inverse=True)
        models=[]
        for j,name in enumerate(NAMES):
            p=np.load(PRED/f'{name}_{f}.npy')
            assert len(p)==len(g) and np.all((0<=p)&(p<=1))
            row=df.loc[(df.fold==f)&(df.experiment==name)].iloc[0]
            scores=top_fraction_metrics(y,p)
            assert scores['True_Positive']==row.top10_tp and scores['Alerted']==1986
            assert abs(scores['PR_AUC']-row.ap)<1e-12 and abs(scores['Brier_Score']-row.brier)<1e-12
            observed[f-1,j]=scores['PR_AUC']
            models.append(ranked(y,p))
        for i in range(n):
            counts=np.bincount(rng.integers(0,len(patients),len(patients)),minlength=len(patients))
            w=counts[idx]
            for j,model in enumerate(models):
                ap=weighted_ap(model,w)
                if i==0:
                    p=np.load(PRED/f'{NAMES[j]}_{f}.npy')
                    assert abs(ap-average_precision_score(y,p,sample_weight=w))<1e-12
                aps[i,j]+=ap/5.
    summary=pd.read_csv(OUT/'summary.csv').set_index('experiment').loc[NAMES]
    np.testing.assert_allclose(summary.mean_ap,observed.mean(axis=0),atol=1e-12,rtol=0)
    delta=aps[:,1:]-aps[:,[0]]
    low,high=np.quantile(delta,[.025,.975],axis=0)
    table=pd.DataFrame(dict(experiment=NAMES[1:],delta_ap=summary.delta_ap.values[1:],
        ci_low=low,ci_high=high,replicates=n))
    table.to_csv(OUT/'paired_patient_bootstrap.csv',index=False)
    print(table.to_string(index=False))
    print('Checked the team baseline and 35 held-out prediction sets, 99,343 encounters, 69,990 patients.')
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws',type=int,default=2000)
    audit(parser.parse_args().draws)
