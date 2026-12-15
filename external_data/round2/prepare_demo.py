"""Survey-derived features. All rates are computed outside UCI."""
from pathlib import Path
from zipfile import ZipFile
import pandas as pd
import numpy as np
D=Path(__file__).resolve().parent
C=D.parent/'cache'
OUT=D/'lookups'
OUT.mkdir(exist_ok=True)
K=['decade','sex','race']
def demo_keys(x):
    return pd.DataFrame({'decade':(x.age//10*10).clip(upper=80).astype(int),
        'sex':x.gender.map({'Male':1,'Female':2}).fillna(-1).astype(int),
        'race':x.race.replace('__MISSING__','Unknown'),
        'payer':x.payer_code.map({'MC':'medicare','MD':'medicaid'}).fillna('any')})
def groups(a,cols,by):
    w=a.w.to_numpy()
    v=a[cols].astype(float)
    sums=pd.concat([v.mul(w,axis=0),v.notna().mul(w,axis=0).add_suffix('_w'),v.notna().astype(int).add_suffix('_n')],axis=1)
    if by:
        sums=sums.groupby([a[b] for b in by],sort=False).sum()
    else:
        sums=sums.sum().to_frame().T
    ans=sums[cols].to_numpy()/np.maximum(sums[[k+'_w' for k in cols]].to_numpy(),1e-20)
    ans[sums[[k+'_n' for k in cols]].values<30]=np.nan
    return pd.DataFrame(ans,index=sums.index,columns=cols)
def lookup(a,cols,keys):
    m=pd.DataFrame(index=keys.index,columns=cols,dtype=float)
    for by in [K,K[:2],K[:1],[]]:
        tab=groups(a,cols,by)
        m=m.fillna(keys[by].join(tab,on=by,validate='m:1')[cols] if by else tab.iloc[0])
    assert np.isfinite(m.to_numpy()).all()
    return m
def race(race,hisp,asian=4):
    mapping={1:'Caucasian',2:'AfricanAmerican'}
    if asian:mapping[asian]='Asian'
    return race.map(mapping).fillna('Other').mask(hisp,'Hispanic')
def keys(use_payer=False):
    x=pd.read_pickle(C/'base.pkl')[1]
    return demo_keys(x)[K+(['payer'] if use_payer else [])].drop_duplicates().reset_index(drop=True)
def store(name,key,values):
    assert key.duplicated().sum()==0 and np.isfinite(values.values).all()
    pd.concat([key,values],axis=1).to_csv(OUT/(name+'.csv'),index=False)
    print(name,'profiles',len(values.drop_duplicates()),'features',values.columns.tolist(),flush=True)
def gss():
    use='age sex race hispanic trust happy socfrend socrel socommun satfin wtssps'.split()
    d=pd.concat([pd.read_stata(C/f'gss{y:02}.zip',columns=use,convert_categoricals=False)
                 for y in range(0,9,2)],ignore_index=True)
    d=d.dropna(subset=['age','sex','race','hispanic','wtssps'])
    a=pd.DataFrame(dict(decade=(d.age//10*10).clip(upper=80),sex=d.sex,
        race=race(d.race,d.hispanic.gt(1),None),w=d.wtssps))
    cols=[]
    for k,levels in [('trust',[1]),('happy',[3]),('socfrend',[1,2]),('socrel',[1,2]),('socommun',[1,2]),('satfin',[3])]:
        col='gss_'+k
        a[col]=d[k].isin(levels).astype(float).where(d[k].notna())
        cols.append(col)
    k=keys()
    print('GSS',len(a),a.w.min(),a.w.max(),flush=True)
    store('gss',k,lookup(a,cols,k.replace({'race':{'Asian':'Other'}})))
def read_acs(path,cols):
    with ZipFile(path) as z:
        return pd.concat([pd.read_csv(z.open(n),usecols=cols.split(),na_values=[' ','  ','   '],low_memory=False)
                          for n in z.namelist() if n.lower().endswith('.csv')],ignore_index=True)
def acs():
    h=read_acs(C/'acs_h08.zip','SERIALNO TYPE NP VEH GRPIP OCPIP')
    p=read_acs(C/'acs08.zip','SERIALNO AGEP SEX RAC1P HISP HINS3 HINS4 MIG ENG LANX POVPIP PWGTP')
    d=p.merge(h.loc[h.TYPE==1],on='SERIALNO',how='inner',validate='m:1')
    assert len(d)==h.loc[h.TYPE==1,'NP'].sum()
    del h,p
    a=pd.DataFrame(dict(decade=(d.AGEP//10*10).clip(upper=80),sex=d.SEX,
        race=race(d.RAC1P,d.HISP.gt(1),6).astype('category'),w=d.PWGTP))
    a['no_car']=(d.VEH==0).astype(float).where(d.VEH.notna())
    a['alone']=(d.NP==1).astype(float)
    a['moved']=(d.MIG>1).astype(float).where(d.MIG.notna())
    cost=d.GRPIP.fillna(d.OCPIP)
    a['cost_burden']=(cost>=30).astype(float).where(cost.notna())
    a['limited_english']=(d.ENG>=2).astype(float).where(d.LANX.notna())
    a['poverty']=(d.POVPIP<100).astype(float).where(d.POVPIP.notna())
    cols=list(a.columns[4:])
    print('ACS',len(a),d.SERIALNO.nunique(),d.HINS3.eq(1).sum(),d.HINS4.eq(1).sum(),flush=True)
    k=keys()
    base=lookup(a,cols,k)
    store('acs',k,base)
    full=keys(True)
    val=full.merge(pd.concat([k,base],axis=1),on=K,how='left',validate='m:1')[cols]
    for label,v in [('medicare','HINS3'),('medicaid','HINS4')]:
        mask=full.payer.eq(label)
        sub=a.loc[d[v].eq(1)]
        val.loc[mask,cols]=lookup(sub,cols,full.loc[mask,K]).to_numpy()
    store('acs_payer',full,val)
if __name__=='__main__':
    gss()
    acs()
