"""External features on top of the unmodified, published 49-column CatBoost."""
import argparse, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import numpy as np, pandas as pd
from prepare_demo import demo_keys, K, D, C, OUT
sys.path.insert(0,str(D.parent))
from run import PRED,TRIALS
from run_paper_fair_comparison import fit_catboost
from sklearn.metrics import average_precision_score
NEW=['gss','acs','acs_payer','nhts','nhds','nhds_ccs']
DEST=C/'second_round'
DEST.mkdir(exist_ok=True)
def make(x,name):
    if name in ['nhds','nhds_ccs']:
        tab=pd.read_csv(OUT/(name+'.csv'),dtype={'raw':str},keep_default_na=False,float_precision='round_trip').set_index('raw',verify_integrity=True)
        add=pd.concat([tab.loc[x['diag_'+str(i)]].reset_index(drop=True).add_suffix('_'+str(i)) for i in (1,2,3)],axis=1)
    else:
        tab=pd.read_csv(OUT/(name+'.csv'),float_precision='round_trip')
        on=K+(['payer'] if name=='acs_payer' else [])
        k=demo_keys(x)[on]
        add=k.merge(tab,on=on,how='left',validate='m:1',sort=False)
        assert k.equals(add[on])
        add=add.drop(columns=on)
    extra=add.select_dtypes(include=['object','string']).columns.tolist()
    assert len(x)==len(add)==99343 and not add.isna().any().any()
    assert np.isfinite(add.drop(columns=extra).to_numpy(dtype=float)).all()
    assert not set(add)&set(x)
    return pd.concat([x,add],axis=1),extra
def fit(task):
    name,fold=task
    ref,x,cat,choices=pd.read_pickle(C/'base.pkl')
    assert x.shape==(99343,49) and ref.groupby('patient_nbr').Fold.nunique().max()==1
    z,extra=make(x,name)
    te=ref.Fold==fold
    _,p=fit_catboost(z.loc[~te].reset_index(drop=True),ref.loc[~te,'y_true'].to_numpy(dtype=int),
        z.loc[te].reset_index(drop=True),cat+extra,choices.loc[fold],SimpleNamespace(threads=8))
    assert len(p)==te.sum() and np.isfinite(p).all()
    np.save(DEST/f'{name}_{fold}.npy',p)
    print(name,fold,z.shape[1],average_precision_score(ref.loc[te,'y_true'],p),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('names',choices=NEW,nargs='+')
    parser.add_argument('--workers',type=int,default=3)
    opt=parser.parse_args()
    with ProcessPoolExecutor(max_workers=opt.workers) as pool:
        list(pool.map(fit,[(n,f) for n in opt.names for f in range(1,6)]))
