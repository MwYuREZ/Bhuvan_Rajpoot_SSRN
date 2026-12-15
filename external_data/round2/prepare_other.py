"""Construct transportation and independent hospital reference tables."""
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from prepare_demo import K, C, D, OUT, race, keys, lookup, store
sys.path.insert(0,str(D.parent))
from run import CCS
from train_xgboost_ahrq_ccs_prefix import load_ccs, norm_icd9, make_prefix_map, map_ccs

def travel():
    with ZipFile(C/'nhts01.zip') as z:
        a=pd.read_csv(z.open('PERPUB.csv'),usecols=('R_AGE R_SEX HHR_RACE HHR_HISP HHVEHCNT '
            'WTPERFIN DRIVER PTUSED CNTTDTR NWALKTRP').split(),low_memory=False)
    a=a.loc[(a.R_AGE>=0)&a.R_SEX.isin([1,2])&(a.HHR_RACE>0)&(a.HHR_HISP>0)&(a.WTPERFIN>0)]
    g=pd.DataFrame(dict(decade=(a.R_AGE//10*10).clip(upper=80),sex=a.R_SEX,
        race=race(a.HHR_RACE,(a.HHR_HISP==1)|a.HHR_RACE.isin([6,10,11,12]),3),w=a.WTPERFIN))
    g['no_vehicle']=a.HHVEHCNT.eq(0).astype(float).where(a.HHVEHCNT>=0)
    g['non_driver']=a.DRIVER.eq(2).astype(float).where(a.DRIVER.isin([1,2]))
    g['no_transit']=a.PTUSED.eq(6).astype(float).where(a.PTUSED.between(1,6))
    g['no_trips']=a.CNTTDTR.eq(0).astype(float).where(a.CNTTDTR>=0)
    g['no_walking']=a.NWALKTRP.eq(0).astype(float).where(a.NWALKTRP>=0)
    k=keys()
    print('NHTS',len(g),flush=True)
    store('nhts',k,lookup(g,list(g.columns[4:]),k))
def hospital():
    # NHDS 2007 documentation pp. 16–18. Distinct non-newborn discharges.
    with (C/'nhds07.txt').open('rt',encoding='ascii') as f:
        data=[(int(r[20:25]),int(r[12:16]),r[11],r[85],*[r[j:j+5].strip().rstrip('-') for j in range(27,62,5)])
              for r in f if r[2]=='2']
    ds=[f'd{i}' for i in range(1,8)]
    h=pd.DataFrame(data,columns=['w','los','status','admit']+ds)
    assert h.status.isin(list('1234569')).all() and h.admit.isin(list('12349')).all()
    assert (h.w>0).all() and h.los.ge(1).all()
    h['numdx']=(h[ds]!='').sum(axis=1)
    h['facility']=h.status.isin(['3','4']).astype(float).where(h.status.isin(list('12346')))
    h['emergency']=h.admit.eq('1').astype(float).where(h.admit.isin(list('123')))
    fields=['los','numdx','facility','emergency']
    # External marginal rates, each hospitalization counts once per matching prefix.
    global_rates={c:np.average(h[c].dropna(),weights=h.loc[h[c].notna(),'w']) for c in fields}
    long=h[ds].stack().droplevel(1).rename('dx').to_frame()
    long=long.loc[long.dx.ne('')].reset_index().rename(columns={'index':'row'})
    mapping,_=load_ccs(CCS)
    prefixes,ambiguous=make_prefix_map(mapping)
    x=pd.read_pickle(C/'base.pkl')[1]
    diag=[f'diag_{i}' for i in range(1,4)]
    raw=pd.Series(sorted(set(x[diag].to_numpy().ravel())),name='raw')
    normalized=raw.map(norm_icd9)
    orig=normalized.map(lambda c: map_ccs(c,mapping,prefixes,ambiguous)[0])
    for c in diag:
        assert (x[c].map(dict(zip(raw,orig)))==x['ccs_'+c]).all()
    agg,mode,confidence={},{},{}
    long['ccs']=long.dx.map(mapping)
    freq=long.dropna(subset=['ccs']).copy()
    freq['w']=h.w.to_numpy()[freq.row]
    for length in [3,4,5]:
        ids=normalized[normalized.str.len()==length].unique()
        a=long[['row','dx']].copy()
        a['prefix']=a.dx.str[:length]
        a=a.loc[a.prefix.isin(ids)].drop_duplicates(['row','prefix'])
        a=a.join(h[['w']+fields],on='row')
        n=a.groupby('prefix').size()
        table=pd.DataFrame(index=n.index)
        for col in fields:
            table[col]=(a[col]*a.w).groupby(a.prefix).sum()/a.w.where(a[col].notna()).groupby(a.prefix).sum()
        agg.update(table.loc[n>=30].to_dict(orient='index'))
        f=freq.copy()
        f['prefix']=f.dx.str[:length]
        f=f[f.prefix.isin(ids)].drop_duplicates(['prefix','ccs','row'])
        t=f.groupby(['prefix','ccs']).w.sum().unstack(fill_value=0)
        t=t.loc[f.groupby('prefix').row.nunique()>=30]
        mode.update(t.idxmax(axis=1).to_dict())
        confidence.update((t.max(axis=1)/t.sum(axis=1)).to_dict())
    rates=pd.DataFrame([agg.get(s,global_rates) for s in normalized])[fields]
    store('nhds',raw.to_frame(),rates)
    new=orig.where(orig.ne('CCS_AMBIGUOUS'),normalized.map(mode)).fillna('CCS_AMBIGUOUS')
    support=normalized.map(confidence).where(orig.eq('CCS_AMBIGUOUS'),orig.ne('CCS_UNMAPPED').astype(float)).fillna(0)
    codes=pd.DataFrame(dict(inferred_ccs=new,modal_share=support))
    assert codes.inferred_ccs.str.startswith('CCS_').all()
    pd.concat([raw,codes],axis=1).to_csv(OUT/'nhds_ccs.csv',index=False)
    print('NHDS nonnewborn discharges',len(h),'global rates',global_rates,'exact matches to CCS',long.ccs.notna().mean())
    audit=[]
    for c in diag:
        m=x[c].map(dict(zip(raw,new)))
        a=x['ccs_'+c].eq('CCS_AMBIGUOUS')
        audit.append(dict(column=c,usable_reference=x[c].map(norm_icd9).isin(agg).sum(),ambiguous=a.sum(),
                          mapped=(a&m.ne('CCS_AMBIGUOUS')).sum()))
    print(audit)
    pd.DataFrame(audit).to_csv(D/'nhds_coverage.csv',index=False)
if __name__=='__main__':
    travel()
    hospital()
