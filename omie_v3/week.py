"""Weekly level: 7-day mean price from daily origins, with the week's forecast weather and the past weather."""
import warnings; import numpy as np
from omie_v3 import lab,fast
warnings.filterwarnings("ignore")
def table(t):
    y=np.nanmean(t.y,(1,2)); y[np.isnan(t.y).any((1,2))]=np.nan
    m=lambda f:np.nanmean(t[f],(1,2)); d={}
    om=t["omip"][:,:,0]; d["omip"]=np.nanmean(om,1)
    for f in ("pm0","pm1","pm2","pm_mean7","pm_mean14","pm_mean28","pm_med14","pm_max7"): d[f]=t[f][:,0,0]
    for v in ("wind_es","shortwave_es","temperature_es","cloud_es"):
        if f"wd_{v}" not in t.ix: continue
        d["f_"+v]=m("wd_"+v); d["d0_"+v]=t["wlm0_"+v][:,0,0]; d["d1_"+v]=t["wlm1_"+v][:,0,0]; d["m7_"+v]=m("w7_"+v); d["m28_"+v]=m("w28_"+v)
    d["hol"]=m("is_hol"); d["xmas"]=m("xmas"); d["ds"]=m("doy_s"); d["dc"]=m("doy_c")
    return d,y
def fit(X,y,i,days,a,hl,rel):
    r=np.arange(max(0,i-days),i-6); r=r[np.isfinite(y[r])&np.isfinite(X[r]).all(1)]
    w=.5**((i-r)/hl); s=rel[r]; Y=y[r]-s; w=w/w.sum(); m=w@X[r]; sd=np.sqrt(w@(X[r]-m)**2)+1e-9; Z=(X[r]-m)/sd; ym=w@Y
    b=np.linalg.solve((Z*w[:,None]).T@Z+a*np.eye(Z.shape[1]),(Z*w[:,None]).T@(Y-ym)); z=np.clip((X[i]-m)/sd,-4,4)
    return rel[i]+ym+np.where(np.isfinite(z),z,0.)@b  # a missing input counts as its past mean
if __name__=="__main__":
    t=fast.load(); d,y=table(t); I=[t.pos(o) for o in lab.DEV]; print(sorted(d)); 
    e=lambda p:np.abs(np.array(p)-y[I]).mean()
    print("OMIP crudo",e(d["omip"][I]).round(2),"persistencia",e(d["pm_mean7"][I]).round(2))
    P=[c for c in d if c.startswith(("omip","pm"))]; F=[c for c in d if c.startswith("f_")]; L=[c for c in d if c.startswith(("d0_","d1_","m7_","m28_"))]; K=["hol","xmas","ds","dc"]
    for nm,C in {"precio":P,"+tiempo previsto":P+F,"+tiempo previsto y pasado":P+F+L,"+calendario":P+F+L+K,"solo viento":P+[c for c in F+L if "wind" in c]}.items():
        for days,hl in ((365,120),(1095,365)):
            print(f"{nm:28s} {days}",[round(e([fit(np.stack([d[c] for c in C],1),y,i,days,a,hl,d['omip']) for i in I]),2) for a in (.3,1,3)])
