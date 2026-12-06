import numpy as np, pandas as pd, sys, os, json
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from metrics import *
A=sys.argv[1]; REPO=sys.argv[2]
df=pd.read_parquet(A+'/nh_cohort.parquet')
base=pd.read_parquet(REPO+'/results/posthoc/baseline_external_predictions.parquet')
df['y_oa']=((df.mcq160a==1)&(df.mcq195==1)&(df.fnq440.isin([3,4]))).astype(int)
df['y_mob']=(df.fnq440.isin([3,4])).astype(int)
w=df.wt.values; y=df.y_mob.values; p=df.p.values
OUT={}
print("="*72); print("9. SENSITIVITY ANALYSES (mobility-disability target)")
cc=df[['bmi','waist','srh','edu','ncomorb','active','male']].notna().all(axis=1).values
print(f"  complete case         n={cc.sum():5d} ev={int(y[cc].sum()):4d}  AUROC {wauc(y[cc],p[cc],w[cc]):.4f}")
print(f"  unweighted            n={len(y):5d} ev={int(y.sum()):4d}  AUROC {wauc(y,p,np.ones(len(y))):.4f}")
m2=df.fnq440.isin([2,3,4]).values.astype(int)
print(f"  broader (any difficulty)              AUROC {wauc(m2,p,w):.4f}  wprev {np.average(m2,weights=w)*100:.1f}%")
m4=(df.fnq440==4).values.astype(int)
print(f"  most severe (cannot walk at all) ev={int(m4.sum()):3d}  AUROC {wauc(m4,p,w):.4f}  wprev {np.average(m4,weights=w)*100:.2f}%")
no_art=(df.mcq160a==2).values
print(f"  excl. anyone with arthritis dx n={no_art.sum():5d} ev={int(y[no_art].sum()):4d}  AUROC {wauc(y[no_art],p[no_art],w[no_art]):.4f}")
OUT['sens']=dict(cc=wauc(y[cc],p[cc],w[cc]),unw=wauc(y,p,np.ones(len(y))),broad=wauc(m2,p,w),
                 severe4=wauc(m4,p,w),no_art=wauc(y[no_art],p[no_art],w[no_art]),
                 cc_n=int(cc.sum()),cc_ev=int(y[cc].sum()),no_art_n=int(no_art.sum()),no_art_ev=int(y[no_art].sum()),
                 m4_ev=int(m4.sum()))

print("="*72); print("10. PAIRED: 8-item model vs 2-question screen (mobility target)")
p2=base['Physical activity + self-rated health'].values
d2=pd.DataFrame(dict(y=y,p=p,p2=p2,wt=w,stra=df.stra.values,psu=df.psu.values))
bs=psu_boot(d2,lambda g:(wauc(g.y.values,g.p.values,g.wt.values)-wauc(g.y.values,g.p2.values,g.wt.values)),B=2000)
lo,hi=ci(bs); est=wauc(y,p,w)-wauc(y,p2,w)
print(f"  AUROC difference = {est:+.4f} (95% CI {lo:+.4f} to {hi:+.4f})")
OUT['vs2q']=dict(est=est,lo=lo,hi=hi)
p1=base['Self-rated health only'].values
bs=psu_boot(d2.assign(p2=p1),lambda g:(wauc(g.y.values,g.p.values,g.wt.values)-wauc(g.y.values,g.p2.values,g.wt.values)),B=2000)
lo1,hi1=ci(bs); print(f"  vs self-rated health alone = {wauc(y,p,w)-wauc(y,p1,w):+.4f} (95% CI {lo1:+.4f} to {hi1:+.4f})")
OUT['vs1q']=dict(est=wauc(y,p,w)-wauc(y,p1,w),lo=lo1,hi=hi1)

print("="*72); print("11. WHAT A FLAGGED ADULT ACTUALLY HAS (recalibrated 80%-sens threshold)")
prec=np.load(A+'/p_recal_cv.npy')
o=np.argsort(-prec); cum=np.cumsum((w*y)[o])/(w*y).sum(); t=prec[o][np.searchsorted(cum,0.80)]
pos=prec>=t
den=(w*pos).sum()
print(f"  threshold {t*100:.2f}%; {den/w.sum()*100:.1f}% of adults flagged")
for nm,cond in [('severe mobility limitation (any cause)',y==1),
                ('OA-attributed severe limitation',df.y_oa.values==1),
                ('any arthritis diagnosis',(df.mcq160a==1).values),
                ('WG-SS disability',(df.fndadi==1).values)]:
    print(f"    {nm:40s} {(w*(pos&cond)).sum()/den*100:5.1f}% of flagged")
    OUT.setdefault('flagged',{})[nm]=float((w*(pos&cond)).sum()/den)
print("  of all flagged adults WITH severe limitation, share whose limitation is OA-attributed: %.1f%%"%(
    (w*(pos&(df.y_oa.values==1))).sum()/(w*(pos&(y==1))).sum()*100))
json.dump(OUT,open(A+'/res_sens.json','w'),indent=1,default=float)
