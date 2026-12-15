"""Run after inner.py hgb and inner.py cat. Report unweighted mean fold AP."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from inner import CACHE, D, HGB, PRED, TEAM, WORK, masks


def choose(ref, f, reference):
    """Use only the inner validation labels, with the team's 10-point grid."""
    h = np.load(WORK / f'hgb{f}.npz')
    c = np.load(WORK / f'cat{f}.npz')
    _, va = masks(ref, f)
    assert np.array_equal(h['val'], va) and np.array_equal(c['val'], va)
    y = ref.y_true.to_numpy()[va]
    assert abs(ap(y, h['p']) - reference) < 1e-12
    trials = [dict(fold=f, hgb_pct=i*10, catboost_pct=100-i*10,
                   validation_ap=ap(y, w*h['p']+(1-w)*c['p']))
              for i, w in enumerate(np.linspace(0, 1, 11))]
    best = min(trials, key=lambda t: (-t['validation_ap'], abs(t['hgb_pct']-50), t['hgb_pct']))
    return best['catboost_pct'], trials


def main():
    ref = pd.read_pickle(CACHE / 'base.pkl')[0]
    assert len(ref) == ref.encounter_id.nunique() == 99343
    assert ref.groupby('patient_nbr').Fold.nunique().max() == 1
    pub = pd.read_csv(TEAM / 'fold_metrics.csv').set_index(['Variant', 'Policy', 'Fold'])
    grid = pd.read_csv(TEAM / 'validation_weight_grid.csv').query(
        'Variant=="clinical" and HGB_Weight==1').set_index('Fold')
    rows, validation, choices = [], [], []
    for f, g in ref.groupby('Fold'):
        chosen, trials = choose(ref, f, grid.at[f, 'Validation_AP'])
        validation.extend(trials)
        base = pd.read_csv(HGB / f'fold_{f}_oof.csv.gz', float_precision='round_trip')
        base = base.set_index('encounter_id', verify_integrity=True).loc[g.encounter_id]
        cols = ['patient_nbr', 'y_true', 'Fold']
        assert np.array_equal(base[cols].values, g[cols].values)
        y = g.y_true.to_numpy()
        h = base.hgb_base.to_numpy()
        clinical, scf = [np.load(PRED / f'{name}_{f}.npy') for name in ('baseline', 'scf')]
        def score(c, pct):
            return ap(y, (1-pct/100)*h + pct/100*c)
        for pct, policy in ((50,'fixed_50_50'), (70,'exploratory_30_70')):
            assert abs(score(clinical, pct) - pub.at[('clinical',policy,f),'PR_AUC']) < 1e-12
        for pct in range(50, 101, 5):
            a, b = score(clinical,pct), score(scf,pct)
            old = pub.at[('meps','exploratory_30_70',f),'PR_AUC']
            rows.append(dict(fold=f,hgb_pct=100-pct,catboost_pct=pct,scf_ap=b,clinical_ap=a,
                             delta_vs_clinical=b-a,meps_30_70_ap=old,delta_vs_meps_30_70=b-old))
        scf_ap = score(scf,chosen)
        meps_ap = pub.at[('meps','validation_selected',f),'PR_AUC']
        clin_ap = pub.at[('clinical','validation_selected',f),'PR_AUC']
        choices.append(dict(fold=f,hgb_pct=100-chosen,catboost_pct=chosen,scf_ap=scf_ap,
                            meps_selected_ap=meps_ap,delta_vs_meps=scf_ap-meps_ap,
                            clinical_selected_ap=clin_ap,delta_vs_clinical=scf_ap-clin_ap))
    folds = pd.DataFrame(rows)
    summary = folds.drop(columns='fold').groupby(['catboost_pct','hgb_pct'],sort=True).mean().reset_index()
    selected = pd.DataFrame(choices)
    for name, frame in [('weights',summary),('fold_grid',folds),
                        ('validation_grid',pd.DataFrame(validation)),('validation_folds',selected)]:
        frame.to_csv(D / (name+'.csv'),index=False,float_format='%.12f')
    print(summary.to_string(index=False,float_format='%.8f'))
    print(selected.to_string(index=False,float_format='%.8f'))
    print(selected.drop(columns='fold').mean().to_string(float_format='%.9f'))
    print('Folds ahead of MEPS 30/70 by CatBoost %')
    print(folds.delta_vs_meps_30_70.gt(0).groupby(folds.catboost_pct).sum().to_dict())


if __name__ == '__main__':
    main()
