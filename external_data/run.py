"""Seed-777 nonmedical external feature screen. Run from this folder or the project root."""
from pathlib import Path
import argparse, json, sys, os
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
import catboost, sklearn

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
PRED = CACHE / "threads8"
OUT = HERE / "results"
REV = "4a1b13380405a98acfc7f59c4978101ce47f2c5c"
parent_repo=HERE.parent
default_repo=parent_repo if (parent_repo/'scripts/experiments/run_ccs_catboost_5fold.py').is_file() else CACHE / "team"
REPO = Path(os.environ.get("TEAM_REPO",default_repo)).resolve()
team_uci=REPO/"data/raw/uci/diabetic_data.csv"
team_ccs=REPO/"data/raw/ahrq/Single_Level_CCS_2015.zip"
UCI = Path(os.environ.get("UCI_FILE",team_uci if team_uci.is_file() else parent_repo/"data/raw/diabetic_data.csv"))
CCS = Path(os.environ.get("CCS_FILE",team_ccs if team_ccs.is_file() else CACHE/"Single_Level_CCS_2015.zip"))
TRIALS = REPO/"results/ccs_catboost_5fold_seed777"
NAMES = ['baseline','asec','ce','scf','atus','fss','all']
sys.path[:0] = [str(REPO/'scripts/experiments'),str(REPO/'src')]

def prepare(reference=None):
    if not (REPO/'scripts/experiments/run_ccs_catboost_5fold.py').is_file():
        raise FileNotFoundError(f'Check TEAM_REPO or clone {REV} into {CACHE / "team"}. See METHODS.md')
    from run_ccs_catboost_5fold import prepare_features
    from run_ccs_external_catboost_5fold import chosen_ccs_parameters
    from run_paper_fair_comparison import sha256, UCI_SHA256
    from run_cdc_encoder_control import prepare_hospital
    assert sklearn.__version__ == "1.8.0" and sha256(UCI)==UCI_SHA256
    h,_=prepare_hospital(UCI)
    cv=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=777)
    # The upstream reference concatenates the five outer test frames in fold order.
    ref=pd.concat([h.iloc[te][['encounter_id','patient_nbr','target','age','gender','race']].assign(Fold=i)
        for i,(_,te) in enumerate(cv.split(h,h.target,groups=h.patient_nbr),1)],ignore_index=True).rename(columns={'target':'y_true'})
    assert len(ref)==ref.encounter_id.nunique()==99343 and ref.patient_nbr.nunique()==69990
    assert ref.groupby("patient_nbr").Fold.nunique().max()==1
    if reference:
        cols=['encounter_id','patient_nbr','y_true','Fold']
        saved=pd.read_csv(reference,usecols=cols)[cols]
        aligned=ref.set_index('encounter_id').loc[saved.encounter_id].reset_index()
        if not aligned[cols].equals(saved) or saved.encounter_id.nunique()!=len(ref) or len(saved)!=len(ref):
            raise ValueError('Saved encounter, patient, outcome or fold differs from seed-777 reconstruction')
        ref=aligned
    publ=pd.read_csv(TRIALS/'fold_metrics.csv').query("Model=='catboost_raw_plus_ccs'").set_index("Fold")
    for f,g in ref.groupby("Fold"):
        assert (len(g),g.patient_nbr.nunique())==(publ.at[f,'Test_Rows'],publ.at[f,'Test_Patients'])
        assert abs(g.y_true.mean()-publ.at[f,'Positive_Rate'])<1e-12
    x,cat=prepare_features(argparse.Namespace(hospital=UCI,ccs_file=CCS),ref)['append']
    assert list(x)==json.loads((TRIALS/'run.json').read_text())['features']['append']
    choices=chosen_ccs_parameters(TRIALS/'catboost_inner_trials.csv')
    pd.to_pickle((ref,x,cat,choices),CACHE/'base.pkl')
    print(ref[['age','gender','race']].apply(lambda c:c.unique().tolist()).to_string(),flush=True)
    record=dict(reference_commit=REV,uci_sha256=sha256(UCI),ccs_sha256=sha256(CCS),rows=len(ref),patients=ref.patient_nbr.nunique(),
        split_seed=777,catboost_seed=2026,sklearn=sklearn.__version__,catboost=catboost.__version__,pandas=pd.__version__,
        choices=choices[['Depth','Trees']].to_dict(orient='index'),features=list(x),categorical=cat)
    record['order']='saved reference' if reference else 'fold concatenation in original UCI order within each fold'
    record['catboost_threads']=8
    (OUT/'protocol.json').write_text(json.dumps(record,indent=2))
    print(choices[['Depth','Trees']].to_string(),flush=True)

def fit(task):
    from run_paper_fair_comparison import fit_catboost
    name,fold,threads=task
    ref,x,cat,choices=pd.read_pickle(CACHE/'base.pkl')
    if name!='baseline':
        add=pd.read_csv(CACHE/'features.csv',float_precision='round_trip')
        assert ref.encounter_id.equals(add.pop('encounter_id'))
        if name!='all': add=add.filter(regex='^'+name+'_')
        assert add.shape[1]>0 and np.isfinite(add.values).all()
        x=pd.concat([x,add],axis=1)
    te=ref.Fold.eq(fold)
    _,p=fit_catboost(x.loc[~te].reset_index(drop=True),ref.loc[~te,'y_true'].to_numpy(dtype=int),
        x.loc[te].reset_index(drop=True),cat,choices.loc[fold],argparse.Namespace(threads=threads))
    assert len(p)==te.sum() and np.isfinite(p).all()
    np.save(PRED/f'{name}_{fold}.npy',p)
    print(name,fold,len(x.columns),average_precision_score(ref.loc[te,'y_true'],p),flush=True)

def report(names):
    ref,x,cat,choices=pd.read_pickle(CACHE/'base.pkl')
    pub=pd.read_csv(TRIALS/'fold_metrics.csv').query("Model=='catboost_raw_plus_ccs'").set_index("Fold")
    rows=[]
    for f,g in ref.groupby('Fold'):
        for name in names:
            p=np.load(PRED/f'{name}_{f}.npy')
            y=g.y_true.to_numpy()
            assert len(y)==len(p)
            k=int(.1*len(y))
            rows.append(dict(experiment=name,fold=f,n=len(y),ap=average_precision_score(y,p),
                top10_tp=int(y[np.argsort(-p,kind='stable')[:k]].sum()),brier=np.mean((y-p)**2),
                repo_baseline=pub.at[f,'PR_AUC']))
    a=pd.DataFrame(rows)
    base=a[a.experiment=='baseline'].set_index('fold')
    if not np.allclose(base.ap,base.repo_baseline,rtol=0,atol=1e-12):
        print('WARNING: Replayed baseline does not match the team report.',flush=True)
    a['delta_ap']=a.ap-a.fold.map(base.ap)
    a['delta_top10_tp']=a.top10_tp-a.fold.map(base.top10_tp)
    tab=a.groupby('experiment',sort=False).agg(mean_ap=('ap','mean'),delta_ap=('delta_ap','mean'),
        wins=('delta_ap',lambda v:(v>0).sum()),top10_tp=('top10_tp','sum'),delta_top10_tp=('delta_top10_tp','sum'),
        mean_brier=('brier','mean'))
    print(base[['ap','repo_baseline']].to_string(),flush=True)
    print(tab.to_string(float_format=lambda v:f'{v:.9f}'),flush=True)
    # A short SCF rerun should not replace the full survey comparison.
    dest = OUT if set(names) == set(NAMES) else CACHE
    a.to_csv(dest/'fold_results.csv',index=False)
    tab.to_csv(dest/'summary.csv')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--reference',type=Path,help='Optional team meps_event_ccs_group_hgb_seed777/oof_all.csv')
    parser.add_argument('--join',action='store_true',help='Attach the distributed demographic lookup before fitting')
    parser.add_argument('--report',action='store_true')
    parser.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--threads',type=int,default=8)
    parser.add_argument('--resume',action='store_true',help='Reuse complete folds for the same input and settings')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    CACHE.mkdir(exist_ok=True)
    if args.reference and not args.prepare: parser.error('--reference requires --prepare')
    if args.prepare: prepare(args.reference)
    if args.join:
        from features import join_saved
        join_saved()
    if args.threads!=8: parser.error('The team reference requires eight CatBoost threads per model.')
    PRED.mkdir(exist_ok=True)
    if not args.report:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(fit,[(n,f,args.threads) for n in args.models for f in range(1,6)
                               if not args.resume or not (PRED/f'{n}_{f}.npy').is_file()]))
    report([n for n in NAMES if n in args.models or n=='baseline'])
