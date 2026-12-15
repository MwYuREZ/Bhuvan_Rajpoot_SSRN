"""Refit the inner models using patient-disjoint validation in each training fold."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import sys,json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import average_precision_score as ap
from threadpoolctl import threadpool_limits
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from run import CACHE, PRED, REPO, UCI, CCS
from run_paper_fair_comparison import fit_catboost
HGB=CACHE/'scf_blend'
PARAMS=json.loads((D/'hgb_params.json').read_text())
TEAM=REPO/'results/validation_selected_ensemble_seed777'
WORK=CACHE/'scf_blend'
WORK.mkdir(exist_ok=True,parents=True)
def masks(ref,f):
    ids=np.flatnonzero(ref.Fold.to_numpy()!=f)
    people=ref.patient_nbr.to_numpy()
    a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=777+f).split(ids,groups=people[ids]))
    tr,va=ids[a],ids[b]
    assert not set(people[tr])&set(people[va])
    assert not set(people[ids])&set(people[ref.Fold==f])
    return tr,va
def inner_cat(f):
    ref,x,cat,sel=pd.read_pickle(CACHE/'base.pkl')
    tr,va=masks(ref,f)
    add=pd.read_csv(CACHE/'features.csv',float_precision='round_trip')
    assert ref.encounter_id.equals(add.encounter_id)
    z=pd.concat([x,add.filter(regex='^scf_')],axis=1)
    assert z.shape==(99343,53)
    _,p=fit_catboost(z.iloc[tr].reset_index(drop=True),ref.y_true.to_numpy(dtype=int)[tr],
        z.iloc[va].reset_index(drop=True),cat,sel.loc[f],SimpleNamespace(threads=8))
    np.savez(WORK/f'cat{f}.npz',val=va,p=p)
    print('SCF CatBoost validation',f,ap(ref.y_true.to_numpy()[va],p),flush=True)
def inner_hgb():
    from run_dual_external_meps_nhanes import hospital_frame
    from run_nested_hgb_blend import encode_frames,hgb_model
    ref=pd.read_pickle(CACHE/'base.pkl')[0]
    hospital,cols=hospital_frame(SimpleNamespace(hospital=UCI,ccs_file=CCS),ref)
    expected=pd.read_csv(TEAM/'validation_weight_grid.csv').query('Variant=="clinical" and HGB_Weight==1').set_index('Fold')
    for f in range(1,6):
        tr,va=masks(ref,f)
        y=ref.y_true.to_numpy(dtype=int)
        params=PARAMS[str(f)]
        with threadpool_limits(limits=5):
            a,b,_=encode_frames(hospital.iloc[tr],hospital.iloc[va],hospital.iloc[va],cols,100)
            p=hgb_model(777+f,params,early_stopping=False).fit(a,y[tr]).predict_proba(b)[:,1]
        print('HGB validation',f,ap(y[va],p),'expected',expected.at[f,'Validation_AP'],flush=True)
        np.savez(WORK/f'hgb{f}.npz',val=va,p=p)
if __name__=='__main__':
    if sys.argv[1]=='cat':
        with ProcessPoolExecutor(3) as pool: list(pool.map(inner_cat,range(1,6)))
    elif sys.argv[1]=='hgb': inner_hgb()
    else: raise ValueError('cat or hgb')
