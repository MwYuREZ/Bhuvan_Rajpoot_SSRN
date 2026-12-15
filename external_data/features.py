"""2007 demographic lookups. No UCI outcome, utilization or patient ID is used."""
from pathlib import Path
import hashlib, json, zipfile
import pandas as pd
import numpy as np
HERE=Path(__file__).resolve().parent
CACHE=HERE/'cache'
OUT=HERE/'results'
KEY=['decade','sex','race']
def demo(age,sex,race,w,unit):
    frame=pd.DataFrame(dict(decade=(age//10*10).clip(upper=80),sex=sex,race=race,w=w,unit=unit))
    assert (frame.w>0).all() and frame.sex.isin([1,2]).all()
    return frame
def ethnicity(race,hispanic):
    return race.map({1:'Caucasian',2:'AfricanAmerican',4:'Asian'}).fillna('Other').mask(hispanic==1,'Hispanic')
def asec():
    # 2007 March CPS person records. Codebook positions below are 1-based inclusive.
    positions=[(15,16),(20,20),(22,23),(24,25),(27,27),(66,73),(440,447),(468,468),(705,705)]
    with zipfile.ZipFile(CACHE/'asec.zip') as z, z.open(z.namelist()[0]) as f:
        a=pd.DataFrame(([int(row[l-1:r]) for l,r in positions] for row in f if row[:1]==b'3'),
            columns='age sex educ race hisp w income pov labor'.split())
    a=a[a.w>0].copy()
    assert a.age.between(0,85).all() and a.pov.isin(range(1,5)).all()
    g=demo(a.age,a.sex,ethnicity(a.race,a.hisp),a.w,a.index)
    g['asec_income']=a.income.where(a.age>=15)
    g['asec_unemployment']=a.labor.isin([3,4]).astype(float).where(a.labor.between(1,4) & (a.age>=16))
    g['asec_poverty']=a.pov.eq(1).astype(float)
    g['asec_bachelors']=a.educ.ge(43).astype(float).where(a.educ.between(31,46) & (a.age>=25))
    return g
def scf():
    a=pd.read_csv(CACHE/'scf.zip',usecols='AGE HHSEX RACECL4 WGT YY1 DEBT SAVING ASSET CCBAL'.split())
    assert a.groupby('YY1').size().eq(5).all()
    race=a.RACECL4.map({1:'Caucasian',2:'AfricanAmerican',3:'Hispanic',4:'Other'})
    g=demo(a.AGE,a.HHSEX,race,a.WGT/5,a.YY1)
    for k in ['DEBT','SAVING','ASSET','CCBAL']:g['scf_'+k.lower()]=a[k]
    return g
def atus():
    a=pd.read_csv(CACHE/'atus.gz',usecols=lambda s:s in ['TUCASEID','TUYEAR','TEAGE','TESEX','PTDTRACE','PEHSPNON','TUFNWGTP',
        't010101','t180501','t120101'] or s.startswith(('t0501','t1203')))
    a=a[a.TUYEAR==2007].copy()
    assert a.TUCASEID.nunique()==len(a)==12248
    g=demo(a.TEAGE,a.TESEX,ethnicity(a.PTDTRACE,a.PEHSPNON),a.TUFNWGTP,a.TUCASEID)
    g['atus_work']=a.filter(regex='^t0501').sum(axis=1)
    g['atus_sleep']=a.t010101
    g['atus_work_travel']=a.t180501
    g['atus_leisure']=a.filter(regex='^t1203').sum(axis=1)
    g['atus_social']=a.t120101
    assert g.filter(regex='^atus_').sum(axis=1).between(0,1440).all()
    return g

def weighted(g,k):
    # Decline small cells before expanding the key. Check each feature's eligible denominator.
    group=g.dropna(subset=[k]).copy()
    group['v']=group[k]*group.w
    for keys in [KEY,KEY[:2],KEY[:1],[]]:
        if not keys:
            yield 'all',np.average(group[k],weights=group.w)
            continue
        tab=group.groupby(keys,sort=False).agg(total=('v','sum'),weight=('w','sum'),n=('unit','nunique'))
        yield '+'.join(keys),(tab.total/tab.weight).where(tab.n>=30)

def lookup(g,tag,keys):
    out=pd.DataFrame(index=keys.index)
    k2=keys.copy()
    if tag=='scf': k2['race']=k2.race.replace('Asian','Other')
    for k in g.filter(regex='^'+tag+'_'):
        v=pd.Series(np.nan,index=keys.index)
        for level,tab in weighted(g,k):
            if level=='all':v=v.fillna(tab)
            else:
                aligned=k2.join(tab.rename('val'),on=level.split('+'),validate='m:1')
                v=v.fillna(aligned.val)
        out[k]=v
    return out
def uci_keys():
    ref=pd.read_pickle(CACHE/'base.pkl')[0][['encounter_id','age','gender','race']].copy()
    key=pd.DataFrame({'decade':ref.age.str.extract(r'(\d+)',expand=False).astype(int).clip(upper=80),
                      'sex':ref.gender.map({'Male':1,'Female':2}).fillna(-1).astype(int),
                      'race':ref.race.fillna('Unknown')})
    return ref, key

def join_saved(check_only=False):
    ref,key=uci_keys()
    values=pd.read_csv(OUT/'group_lookup.csv',float_precision='round_trip')
    assert list(values)[:3]==KEY and len(values.columns)==22
    merged=key.merge(values,on=KEY,how='left',sort=False,validate='m:1')
    assert key.equals(merged[KEY]) and len(merged)==99343 and np.isfinite(merged.iloc[:,3:].values).all()
    features=pd.concat([ref[['encounter_id']],merged.iloc[:,3:]],axis=1)
    if check_only:
        pd.testing.assert_frame_equal(features,pd.read_csv(CACHE/'features.csv',float_precision='round_trip'),check_exact=True)
    else:
        features.to_csv(CACHE/'features.csv',index=False)

def build():
    ref,key=uci_keys()
    keys=key.drop_duplicates().reset_index(drop=True)
    table=pd.read_csv(HERE/'published_2007.csv').set_index('group')
    ce=table.loc[table.survey.eq('ce'),['housing','entertainment','transportation','food']].add_prefix('ce_')
    # Equal overlap of ages in each UCI ten-year band. No interpolation of individual age.
    annual=ce.iloc[np.searchsorted([25,35,45,55,65,75],np.arange(100),side='right')]
    annual=annual.groupby(np.arange(100)//10*10).mean()
    fss=table.loc[table.survey.eq('fss'),['insecure_pct','very_low_pct']].add_prefix('fss_')/100
    values=keys.copy()
    audit={}
    for tag,fn in [('asec',asec),('scf',scf),('atus',atus)]:
        g=fn()
        vals=lookup(g,tag,keys)
        values=pd.concat([values,vals],axis=1)
        audit[tag]={'source_rows':len(g),'distinct_units':int(g.unit.nunique())}
    values=values.join(annual,on='decade',validate='m:1')
    values=values.join(fss,on=keys.race.replace({'Asian':'Other','Unknown':'All'}),validate='m:1').drop(columns='key_0',errors='ignore')
    cols=[c for name in ['asec','ce','scf','atus','fss'] for c in values if c.startswith(name+'_')]
    assert len(cols)==19
    feats=key.merge(values,on=KEY,how='left',sort=False,validate='m:1')
    assert key.equals(feats[KEY]) and len(feats)==99343 and np.isfinite(feats[cols].values).all()
    for tag in ['asec','ce','scf','atus','fss']:
        sub=feats.filter(regex='^'+tag+'_')
        audit.setdefault(tag,{})['profiles']=len(sub.drop_duplicates())
        audit[tag]['features']=list(sub)
    pd.concat([ref[['encounter_id']],feats[cols]],axis=1).to_csv(CACHE/'features.csv',index=False)
    values[KEY+cols].to_csv(OUT/'group_lookup.csv',index=False)
    join_saved(check_only=True)
    audit['sha256']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [CACHE/'asec.zip',CACHE/'atus.gz',CACHE/'scf.zip',HERE/'published_2007.csv',CACHE/'features.csv']}
    (OUT/'features.json').write_text(json.dumps(audit,indent=2))
    print(audit)
if __name__=='__main__':build()
