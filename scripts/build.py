import numpy as np, pandas as pd, os, sys, json
DD = sys.argv[1]; OUT = sys.argv[2]
def rd(f): return pd.read_sas(os.path.join(DD,f+'.xpt'), format='xport')
demo=rd('DEMO_L'); bmx=rd('BMX_L'); mcq=rd('MCQ_L'); paq=rd('PAQ_L'); fnq=rd('FNQ_L'); huq=rd('HUQ_L')

d = demo[['SEQN','RIDSTATR','RIDAGEYR','RIAGENDR','DMDEDUC2','WTMEC2YR','SDMVPSU','SDMVSTRA']].copy()
d = d.merge(bmx[['SEQN','BMXBMI','BMXWAIST']],on='SEQN',how='left')
d = d.merge(mcq[['SEQN','MCQ160A','MCQ195','MCQ160F','MCQ010','MCQ220']],on='SEQN',how='left')
d = d.merge(paq[['SEQN','PAD790Q','PAD790U','PAD800','PAD810Q','PAD810U','PAD820']],on='SEQN',how='left')
d = d.merge(fnq[['SEQN','FNQ440','FNQ410','FNQ430','FNQ450','FNQ460','FNQ470','FNDADI','FNDAEDI']],on='SEQN',how='left')
d = d.merge(huq[['SEQN','HUQ010']],on='SEQN',how='left')
for c in ['PAD790U','PAD810U']:
    d[c]=d[c].apply(lambda v: v.decode().strip() if isinstance(v,bytes) else v)

def clean(s, valid):
    return s.where(s.isin(valid))
# --- outcome components
mcq160a = clean(d['MCQ160A'],[1,2])
mcq195  = clean(d['MCQ195'],[1,2,3,4])
fnq440  = clean(d['FNQ440'],[1,2,3,4])

# --- predictors
male = (clean(d['RIAGENDR'],[1,2])==1).astype(float)
male[clean(d['RIAGENDR'],[1,2]).isna()]=np.nan
age = d['RIDAGEYR'].astype(float)
bmi = d['BMXBMI'].astype(float); waist = d['BMXWAIST'].astype(float)
srh = clean(d['HUQ010'],[1,2,3,4,5]).astype(float)
e = clean(d['DMDEDUC2'],[1,2,3,4,5])
edu = pd.Series(np.nan,index=d.index)
edu[e.isin([1,2])]=0; edu[e==3]=1; edu[e.isin([4,5])]=2
def yesno(s):
    s=clean(s,[1,2]); return s.map({1:1.0,2:0.0})
ncomorb = yesno(d['MCQ160F'])+yesno(d['MCQ010'])+yesno(d['MCQ220'])

UF={'D':7.0,'W':1.0,'M':12.0/52.0,'Y':1.0/52.0}
def lt_min(q,u,m):
    q=q.astype(float).where(~q.isin([7777,9999]))
    q=q.mask(q.abs()<1e-6,0.0)
    m=m.astype(float).where(~m.isin([7777,9999]))
    m=m.mask(m.abs()<1e-6,0.0)
    uf=u.map(UF)
    out=pd.Series(np.nan,index=q.index)
    out[q==0]=0.0                                 # explicitly никогда -> 0 minutes
    ok=(q>0)&q.notna()&m.notna()&uf.notna()
    out[ok]=(q[ok]*uf[ok]*m[ok])
    return out
modmin=lt_min(d['PAD790Q'],d['PAD790U'],d['PAD800'])
vigmin=lt_min(d['PAD810Q'],d['PAD810U'],d['PAD820'])
mvpa = modmin + 2*vigmin
active = (mvpa>=150).astype(float); active[mvpa.isna()]=np.nan

df = pd.DataFrame(dict(SEQN=d['SEQN'],ridstatr=d['RIDSTATR'],age=age,male=male,bmi=bmi,waist=waist,
    srh=srh,edu=edu,ncomorb=ncomorb,active=active,mvpa=mvpa,
    mcq160a=mcq160a,mcq195=mcq195,fnq440=fnq440,
    fndadi=clean(d['FNDADI'],[1,2]), fndaedi=clean(d['FNDAEDI'],[1,2]),
    wt=d['WTMEC2YR'],psu=d['SDMVPSU'],stra=d['SDMVSTRA']))
for c in ['FNQ410','FNQ430','FNQ450','FNQ460','FNQ470']:
    df[c.lower()]=clean(d[c],[1,2,3,4])

# eligibility
elig = (df.ridstatr==2)&(df.age>=40)&(df.age<=79)
print("MEC examined 40-79:", int(elig.sum()))
oa_dx = (df.mcq160a==1)&(df.mcq195==1)
dx_ok = (df.mcq160a==2)|((df.mcq160a==1)&df.mcq195.notna())
out_ok = dx_ok & df.fnq440.notna()
coh = elig & out_ok
print("outcome observed:", int(coh.sum()))
df=df[coh].copy().sort_values('SEQN').reset_index(drop=True)
df['y_oa'] = ((df.mcq160a==1)&(df.mcq195==1)&(df.fnq440.isin([3,4]))).astype(int)
print("events y_oa:", int(df.y_oa.sum()), " weighted prev: %.4f"%(np.average(df.y_oa,weights=df.wt)))
# frozen score
MED=dict(age=59.0,bmi=24.004,waist=85.4,srh=3.0,ncomorb=0.0)
X=df.copy()
for k,v in MED.items(): X[k]=X[k].fillna(v)
X['male']=X['male'].fillna(0.0); X['active']=X['active'].fillna(0.0)
X['edu']=X['edu'].fillna(2.0)
mid=(X.edu==1).astype(float); hi=(X.edu==2).astype(float)
eta=(-14.746608 + 0.066878*X.age + 0.089731*X.bmi + 0.011020*X.waist
     + 1.078028*X.srh + 0.051202*X.ncomorb - 0.858485*X.male
     - 0.820832*X.active - 0.373752*mid - 0.683683*hi)
df['p']=1/(1+np.exp(-eta)); df['eta']=eta
df.to_parquet(os.path.join(OUT,'nh_cohort.parquet'))
print("mean p (weighted): %.5f"%np.average(df.p,weights=df.wt))
# compare with released predictions
rel=pd.read_parquet(sys.argv[3])
print("released n",len(rel),"my n",len(df))
a=np.sort(rel['probability'].values); b=np.sort(df['p'].values)
if len(a)==len(b):
    print("max abs diff (sorted): %.3e"%np.max(np.abs(a-b)))
    print("row-order corr: %.6f"%np.corrcoef(rel['probability'].values,df['p'].values)[0,1])
    print("released labels sum",int(rel['label'].sum()),"mine",int(df.y_oa.sum()))
