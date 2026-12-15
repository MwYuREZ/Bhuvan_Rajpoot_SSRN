"""Patient-paired inference for both rounds, on saved predictions only."""
import argparse
import pandas as pd
import numpy as np
from screen import C,D,DEST,NEW,PRED,TRIALS
from run import NAMES
from diabetes_project.paper_comparison import top_fraction_metrics
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
RESULTS=D/'results'
RESULTS.mkdir(exist_ok=True)
SEED=17777
def ranked(y,p):
    # Each positive contributes its weight times precision at the end of its score tie.
    order=np.argsort(-p,kind='stable')
    positives=np.flatnonzero(y[order]==1)
    ends=np.flatnonzero(np.r_[np.diff(p[order])!=0,True])
    ends=ends[np.searchsorted(ends,positives)]
    return order,positives,ends,np.searchsorted(positives,ends,side='right')-1
def apw(w,model):
    ix,pos,ends,pe=model
    ws=w[ix]
    wp=ws[pos]
    tp=np.cumsum(wp)
    assert tp[-1]>0
    return np.sum(wp*tp[pe]/np.maximum(np.cumsum(ws)[ends],1))/tp[-1]
def measure(names,n):
    ref,x,_,_=pd.read_pickle(C/'base.pkl')
    assert len(ref)==ref.encounter_id.nunique()==99343 and ref.patient_nbr.nunique()==69990
    assert ref.groupby('patient_nbr').Fold.nunique().max()==1
    assert set(ref.Fold)==set(range(1,6)) and x.shape==(99343,49)
    published=pd.read_csv(TRIALS/'fold_metrics.csv').query("Model=='catboost_raw_plus_ccs'").set_index('Fold')
    rows=[]
    sims=np.zeros((n,len(names)))
    for f,g in ref.groupby('Fold'):
        y=g.y_true.to_numpy(dtype=int)
        people,index=np.unique(g.patient_nbr.to_numpy(),return_inverse=True)
        models=[]
        raw=[]
        for name in names:
            prob=np.load((PRED if name in NAMES else DEST)/f'{name}_{f}.npy')
            assert prob.shape==y.shape and np.all((prob>=0)&(prob<=1))
            r=top_fraction_metrics(y,prob)
            if name=='baseline':
                for metric,v in r.items(): assert abs(v-published.at[f,metric])<1e-12
            assert r['Alerted']==1986
            rows.append(dict(fold=f,model=name,ap=r['PR_AUC'],tp10=r['True_Positive'],brier=r['Brier_Score']))
            models.append(ranked(y,prob))
            raw.append(prob)
        rng=np.random.default_rng(SEED+f)
        for t in range(n):
            size=len(people)
            w=np.bincount(rng.integers(size,size=size),minlength=size)[index]
            for j,m in enumerate(models):
                v=apw(w,m)
                if t==0: assert abs(v-average_precision_score(y,raw[j],sample_weight=w))<1e-12
                sims[t,j]+=v/5
        print('validated',len(names),'models on fold',f,flush=True)
    return pd.DataFrame(rows),sims
def write(df,sims,names,n):
    ap=df.pivot(index='fold',columns='model',values='ap')[names]
    tp=df.pivot(index='fold',columns='model',values='tp10')[names]
    obs=ap.mean().values
    est=obs[1:]-obs[0]
    delta=sims[:,1:]-sims[:,[0]]
    # Familywise bands from the bootstrap maximum of standardized, centered errors.
    se=delta.std(axis=0,ddof=1)
    q=np.quantile(np.abs((delta-est)/se).max(axis=1),.95)
    bounds=np.quantile(delta,[.025,.975],axis=0)
    summary=[]
    for j,k in enumerate(names):
        a=dict(model=k,mean_ap=obs[j],delta_ap=obs[j]-obs[0],fold_wins=int((ap[k]>ap.baseline).sum()),
               top10_tp=int(tp[k].sum()),extra_tp=int(tp[k].sum()-tp.baseline.sum()),
               mean_brier=df[df.model==k].brier.mean())
        if j:
            a.update(ci_low=bounds[0,j-1],ci_high=bounds[1,j-1],
                    simultaneous_low=est[j-1]-q*se[j-1],simultaneous_high=est[j-1]+q*se[j-1])
        summary.append(a)
    tab=pd.DataFrame(summary)
    tab.to_csv(RESULTS/'summary.csv',index=False)
    df['delta_ap']=df.ap-df.fold.map(ap.baseline)
    df.to_csv(RESULTS/'folds.csv',index=False)
    print(tab.round(7).to_string(index=False),flush=True)
    extra=[]
    for k,base in [(k,'scf') for k in NEW]+[('acs_payer','acs')]:
        j,l=names.index(k),names.index(base)
        lo,hi=np.quantile(sims[:,j]-sims[:,l],[.025,.975])
        extra.append(dict(treatment=k,comparison=base,delta_ap=obs[j]-obs[l],ci_low=lo,ci_high=hi,
                          fold_wins=int((ap[k]>ap[base]).sum())))
    pd.DataFrame(extra).to_csv(RESULTS/'contrasts.csv',index=False)
    print('Bootstrap draws',n,'max-statistic 95% quantile',q)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--draws',type=int,default=5000)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        table,samples=measure(NAMES+NEW,args.draws)
        write(table,samples,NAMES+NEW,args.draws)
