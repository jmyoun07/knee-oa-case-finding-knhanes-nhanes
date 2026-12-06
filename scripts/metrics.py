import numpy as np, pandas as pd
def wauc(y,p,w):
    y=np.asarray(y,float);p=np.asarray(p,float);w=np.asarray(w,float)
    uniq,inv=np.unique(p,return_inverse=True)
    negg=np.bincount(inv,weights=w*(y==0),minlength=len(uniq))
    posg=np.bincount(inv,weights=w*(y==1),minlength=len(uniq))
    below=np.concatenate([[0.0],np.cumsum(negg)[:-1]])
    return float((posg*(below+0.5*negg)).sum()/(posg.sum()*negg.sum()))
def wauprc(y,p,w):
    y=np.asarray(y,float);p=np.asarray(p,float);w=np.asarray(w,float)
    o=np.argsort(-p); y=y[o];w=w[o]
    tp=np.cumsum(y*w); fp=np.cumsum((1-y)*w); P=(y*w).sum()
    rec=tp/P; prec=tp/np.maximum(tp+fp,1e-12)
    rec=np.concatenate([[0.0],rec]); prec=np.concatenate([[prec[0]],prec])
    return float(np.sum(np.diff(rec)*prec[1:]))
def wbrier(y,p,w): return float(np.average((np.asarray(p)-np.asarray(y))**2,weights=w))
def logit(p): p=np.clip(p,1e-12,1-1e-12); return np.log(p/(1-p))
def wlogit_fit(y,X,w,offset=None,maxit=200):
    y=np.asarray(y,float);X=np.asarray(X,float);w=np.asarray(w,float)
    if offset is None: offset=np.zeros(len(y))
    b=np.zeros(X.shape[1])
    for _ in range(maxit):
        eta=np.clip(X@b+offset,-500,500); mu=1/(1+np.exp(-eta)); W=w*mu*(1-mu)
        g=X.T@(w*(y-mu)); H=X.T@(X*W[:,None])
        try: step=np.linalg.solve(H+1e-10*np.eye(len(b)),g)
        except np.linalg.LinAlgError: break
        b=b+np.clip(step,-10,10)
        if np.max(np.abs(step))<1e-10: break
    return b
def citl(y,p,w): return float(wlogit_fit(y,np.ones((len(y),1)),w,offset=logit(p))[0])
def oe(y,p,w):
    w=np.asarray(w,float); return float((w*np.asarray(y)).sum()/(w*np.asarray(p)).sum())
def cal_slope(y,p,w):
    X=np.column_stack([np.ones(len(y)),logit(p)])
    b=wlogit_fit(y,X,w); return float(b[1]),float(b[0])
def thr_metrics(y,p,w,t):
    y=np.asarray(y,float);p=np.asarray(p,float);w=np.asarray(w,float)
    pos=p>=t
    tp=(w*(pos&(y==1))).sum(); fp=(w*(pos&(y==0))).sum()
    fn=(w*(~pos&(y==1))).sum(); tn=(w*(~pos&(y==0))).sum()
    return dict(sens=tp/(tp+fn),spec=tn/(tn+fp),ppv=tp/max(tp+fp,1e-12),npv=tn/max(tn+fn,1e-12),
                flag=(tp+fp)/(tp+fp+fn+tn))
def psu_boot(df,fn,B=2000,seed=20260720):
    rng=np.random.default_rng(seed)
    keys=df[['stra','psu']].drop_duplicates()
    by={s:g[['stra','psu']].values for s,g in keys.groupby('stra')}
    idx_map={tuple(k):np.flatnonzero((df.stra.values==k[0])&(df.psu.values==k[1])) for k in keys.values}
    out=[]
    for b in range(B):
        parts=[]
        for s,arr in by.items():
            sel=rng.integers(0,len(arr),len(arr))
            for j in sel: parts.append(idx_map[tuple(arr[j])])
        ii=np.concatenate(parts)
        try: out.append(fn(df.iloc[ii]))
        except Exception: pass
    return np.array(out,dtype=float)
def ci(a,lo=2.5,hi=97.5):
    a=a[np.isfinite(a)]
    return (float(np.percentile(a,lo)),float(np.percentile(a,hi)))
