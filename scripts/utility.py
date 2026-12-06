import numpy as np, pandas as pd, sys, os, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from metrics import *
A=sys.argv[1]
df=pd.read_parquet(A+'/nh_cohort.parquet')
df['y_oa']=((df.mcq160a==1)&(df.mcq195==1)&(df.fnq440.isin([3,4]))).astype(int)
df['y_mob']=(df.fnq440.isin([3,4])).astype(int)
w=df.wt.values; y=df.y_mob.values; p=df.p.values; lp=logit(p)
OUT={}

print("="*72); print("5. RECALIBRATION TO THE MOBILITY-DISABILITY TARGET")
# whole-sample recalibration parameters (the deliverable)
b_int = wlogit_fit(y,np.ones((len(y),1)),w,offset=lp)[0]
b_full= wlogit_fit(y,np.column_stack([np.ones(len(y)),lp]),w)
print(f"  intercept-only correction: +{b_int:.4f} log-odds")
print(f"  logistic recalibration: intercept {b_full[0]:+.4f}, slope {b_full[1]:.4f}")
OUT['recal']=dict(int_only=float(b_int),int_slope=[float(b_full[0]),float(b_full[1])])

# cross-validated (PSU-grouped 10-fold) recalibration -> honest post-recalibration calibration
rng=np.random.default_rng(20260720)
psus=df[['stra','psu']].drop_duplicates().values
fold=dict()
order=rng.permutation(len(psus))
for i,j in enumerate(order): fold[tuple(psus[j])]=i%10
fid=np.array([fold[(s,q)] for s,q in zip(df.stra.values,df.psu.values)])
p_cv_i=np.zeros(len(y)); p_cv_s=np.zeros(len(y))
for k in range(10):
    tr=fid!=k; te=fid==k
    a=wlogit_fit(y[tr],np.ones((tr.sum(),1)),w[tr],offset=lp[tr])[0]
    p_cv_i[te]=1/(1+np.exp(-(lp[te]+a)))
    bb=wlogit_fit(y[tr],np.column_stack([np.ones(tr.sum()),lp[tr]]),w[tr])
    p_cv_s[te]=1/(1+np.exp(-(bb[0]+bb[1]*lp[te])))
for nm,pp in [('original (frozen, no update)',p),('CV intercept-only update',p_cv_i),('CV intercept+slope update',p_cv_s)]:
    d2=pd.DataFrame(dict(y=y,p=pp,wt=w,stra=df.stra.values,psu=df.psu.values))
    bs=psu_boot(d2,lambda g:(oe(g.y.values,g.p.values,g.wt.values),cal_slope(g.y.values,g.p.values,g.wt.values)[0],wbrier(g.y.values,g.p.values,g.wt.values)),B=1000)
    l1,h1=ci(bs[:,0]); l2,h2=ci(bs[:,1]); l3,h3=ci(bs[:,2])
    print(f"  {nm:30s} AUROC {wauc(y,pp,w):.4f}  meanp {np.average(pp,weights=w)*100:5.2f}%  O:E {oe(y,pp,w):.3f} ({l1:.2f}-{h1:.2f})  slope {cal_slope(y,pp,w)[0]:.3f} ({l2:.2f}-{h2:.2f})  Brier {wbrier(y,pp,w):.4f}")
    OUT.setdefault('recal_perf',{})[nm]=dict(auroc=wauc(y,pp,w),meanp=float(np.average(pp,weights=w)),oe=oe(y,pp,w),oe_ci=[l1,h1],slope=cal_slope(y,pp,w)[0],slope_ci=[l2,h2],brier=wbrier(y,pp,w))
prec = p_cv_i

print("="*72); print("6. RISK STRATA (CV-recalibrated probability) - observed weighted prevalence")
bands=[(0,0.02),(0.02,0.05),(0.05,0.10),(0.10,0.20),(0.20,0.40),(0.40,1.01)]
rows=[]
for lo_,hi_ in bands:
    m=(prec>=lo_)&(prec<hi_)
    if m.sum()==0: continue
    sh=w[m].sum()/w.sum(); obs=np.average(y[m],weights=w[m]); cs=(w[m]*y[m]).sum()/(w*y).sum()
    rows.append(dict(band=f"{lo_*100:.0f}-{min(hi_,1)*100:.0f}%",n=int(m.sum()),pop=sh,obs=obs,casesh=cs,meanpred=float(np.average(prec[m],weights=w[m]))))
    print(f"  {rows[-1]['band']:>9s}  n={m.sum():5d}  {sh*100:5.1f}% of adults  predicted {rows[-1]['meanpred']*100:5.1f}%  observed {obs*100:5.1f}%  holds {cs*100:5.1f}% of all cases")
OUT['strata']=rows
# decile gradient
q=np.quantile(prec,np.linspace(0,1,11)); q[0]=-1;q[-1]=2
dec=np.digitize(prec,q[1:-1])
print("  decile observed prevalence:", " ".join(f"{np.average(y[dec==i],weights=w[dec==i])*100:.1f}" for i in range(10)))
OUT['decile_obs']=[float(np.average(y[dec==i],weights=w[dec==i])) for i in range(10)]
top=dec==9; print(f"  top decile: {np.average(y[top],weights=w[top])*100:.1f}% observed, holds {(w[top]*y[top]).sum()/(w*y).sum()*100:.1f}% of cases")
OUT['top_decile']=dict(obs=float(np.average(y[top],weights=w[top])),case_share=float((w[top]*y[top]).sum()/(w*y).sum()))
bot5=dec<5; print(f"  bottom 5 deciles: {np.average(y[bot5],weights=w[bot5])*100:.1f}% observed, holds {(w[bot5]*y[bot5]).sum()/(w*y).sum()*100:.1f}% of cases")
OUT['bottom_half']=dict(obs=float(np.average(y[bot5],weights=w[bot5])),case_share=float((w[bot5]*y[bot5]).sum()/(w*y).sum()))

print("="*72); print("7. OPERATING CHARACTERISTICS (CV-recalibrated score, mobility target)")
def at_sens(target):
    o=np.argsort(-prec); cum=np.cumsum((w*y)[o])/ (w*y).sum()
    k=np.searchsorted(cum,target); t=prec[o][min(k,len(o)-1)]
    return t
rows=[]
for tgt,lab in [(0.70,'70%'),(0.80,'80%'),(0.90,'90%')]:
    t=at_sens(tgt); m=thr_metrics(y,prec,w,t)
    nna=1/m['ppv']; rows.append(dict(target=lab,thr=float(t),**{k:float(v) for k,v in m.items()},nna=float(nna),
        referrals=float(m['flag']*1000),missed=float((1-m['sens'])*np.average(y,weights=w)*1000)))
    print(f"  sens target {lab}: thr {t*100:5.2f}%  sens {m['sens']*100:5.1f}%  spec {m['spec']*100:5.1f}%  PPV {m['ppv']*100:5.1f}%  NPV {m['npv']*100:5.1f}%  refer {m['flag']*1000:5.0f}/1000  missed {(1-m['sens'])*np.average(y,weights=w)*1000:4.1f}/1000  NNA {nna:.1f}")
OUT['operating']=rows
print("  net benefit (weighted) at threshold probabilities:")
nb=[]
for tp in [0.05,0.10,0.15,0.20,0.30]:
    pos=prec>=tp
    tpw=(w*(pos&(y==1))).sum()/w.sum(); fpw=(w*(pos&(y==0))).sum()/w.sum()
    nbm=tpw-fpw*(tp/(1-tp)); prev=np.average(y,weights=w); nball=prev-(1-prev)*(tp/(1-tp))
    nb.append(dict(t=tp,model=float(nbm),treat_all=float(nball)))
    print(f"    pt={tp*100:4.0f}%  model {nbm:+.4f}   treat-all {nball:+.4f}   net TP/1000 {(nbm)*1000:+.1f}")
OUT['netbenefit']=nb

print("="*72); print("8. SUBGROUPS (mobility target, frozen score)")
subs=[('Men',df.male==1),('Women',df.male==0),('Age 40-59',df.age<60),('Age 60-79',df.age>=60),
      ('BMI <30',df.bmi<30),('BMI >=30',df.bmi>=30)]
rows=[]
for nm,m in subs:
    m=m.fillna(False).values if hasattr(m,'fillna') else m
    s=df[m]; ys=y[m]; ps=p[m]; ws=w[m]
    d3=pd.DataFrame(dict(y=ys,p=ps,wt=ws,stra=s.stra.values,psu=s.psu.values))
    bs=psu_boot(d3,lambda g: wauc(g.y.values,g.p.values,g.wt.values),B=1000); lo,hi=ci(bs)
    rows.append(dict(sub=nm,n=int(m.sum()),ev=int(ys.sum()),auroc=wauc(ys,ps,ws),lo=lo,hi=hi,slope=cal_slope(ys,ps,ws)[0]))
    print(f"  {nm:12s} n={m.sum():5d} ev={int(ys.sum()):4d}  AUROC {wauc(ys,ps,ws):.4f} ({lo:.3f}-{hi:.3f})  slope {cal_slope(ys,ps,ws)[0]:.3f}")
OUT['subgroups']=rows
np.save(A+'/p_recal_cv.npy',prec)
json.dump(OUT,open(A+'/res_utility.json','w'),indent=1,default=float)
