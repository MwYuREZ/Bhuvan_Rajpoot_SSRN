"""Rebuild the five CCS-only HGB predictions locally from frozen fold parameters."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

from inner import CACHE, CCS, HGB, PARAMS, UCI
from run_cdc_encoder_control import prepare_hospital
from run_dual_external_meps_nhanes import hospital_frame
from run_nested_hgb_blend import encode_frames, hgb_model


def main():
    ref = pd.read_pickle(CACHE / "base.pkl")[0]
    if ref.groupby("patient_nbr").Fold.nunique().max() != 1:
        raise ValueError("Patient overlap between folds")
    # HGB was fitted in source order. CatBoost uses fold-concatenated order.
    raw, _ = prepare_hospital(UCI)
    ordered = ref.set_index("encounter_id", verify_integrity=True).loc[
        raw.encounter_id
    ].reset_index()
    hospital, cols = hospital_frame(SimpleNamespace(hospital=UCI, ccs_file=CCS), ordered)
    for fold in range(1, 6):
        test = ordered.Fold.eq(fold)
        train, holdout = hospital.loc[~test], hospital.loc[test]
        with threadpool_limits(limits=5):
            x, _, xt = encode_frames(train, train.iloc[:1], holdout, cols, 100)
            model = hgb_model(777 + fold, PARAMS[str(fold)], early_stopping=False)
            model.fit(x, train.target.to_numpy())
            pred = model.predict_proba(xt)[:, 1]
        part = ordered.loc[test, ["encounter_id", "patient_nbr", "y_true", "Fold"]].copy()
        if len(part) != len(pred) or not np.isfinite(pred).all():
            raise ValueError(f"Invalid predictions for fold {fold}")
        part["hgb_base"] = pred
        part.to_csv(HGB / f"fold_{fold}_oof.csv.gz", index=False)
        print(f"Fold {fold} HGB AP {average_precision_score(part.y_true, pred):.9f}", flush=True)


if __name__ == "__main__":
    main()
