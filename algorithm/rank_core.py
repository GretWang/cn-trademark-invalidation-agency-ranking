"""商标无效宣告代理机构排名 —— 核心计算
修正对手基准：未委托代理的对手按其真实基准水平计入，而非机构先验均值
"""
import pandas as pd, numpy as np, json, re

CASES = "work/tm_rank/cases_merged.csv"

def parse_list(v):
    v = str(v).strip()
    if not v: return []
    try:
        x = json.loads(v)
        return [str(i).strip() for i in x if str(i).strip()] if isinstance(x, list) else [str(x)]
    except Exception:
        return [v]

def norm_name(s):
    s = s.replace("（","(").replace("）",")").replace("，",",").replace("　","")
    return re.sub(r"\s+", "", s).strip()

def load_cases():
    ds = pd.read_csv(CASES, dtype=str, keep_default_na=False)
    ds["s"] = ds.outcome.map({"win":1.0,"partial":0.5,"loss":0.0}).astype(float)
    ds["dt"] = pd.to_datetime(ds.verdict_date, errors="coerce", format="mixed", dayfirst=True)
    ds["app_firms"] = ds.plaintiff_lawfirm.map(lambda v:[norm_name(x) for x in parse_list(v)])
    ds["res_firms"] = ds.defendant_lawfirm.map(lambda v:[norm_name(x) for x in parse_list(v)])
    ds["app_clients"] = ds.plaintiff.map(parse_list)
    ds["res_clients"] = ds.defendant.map(parse_list)
    return ds

def long_side(ds, side):
    rows=[]
    opp_col = "res_firms" if side=="app" else "app_firms"
    for cid,s,firms,clients,opp in zip(ds.index, ds.s, ds[f"{side}_firms"], ds[f"{side}_clients"], ds[opp_col]):
        if not firms: continue
        w=1.0/len(firms); ss = s if side=="app" else 1.0-s
        for f in firms:
            rows.append((cid,f,w,ss,clients[0] if clients else "",opp))
    return pd.DataFrame(rows, columns=["cid","firm","w","s","client","opp"])

def eb_prior(df, min_n=10):
    t = df.assign(sw=df.w*df.s).groupby("firm").agg(n=("w","sum"), sw=("sw","sum"))
    t = t[t.n>=min_n]
    mu = t.sw.sum()/t.n.sum(); m=len(t); N=t.n.sum(); mean_inv_n=m/N
    sigma2 = ((t.n*(t.sw/t.n-mu)**2).sum())/N
    denom = mu*(1-mu)*(1-mean_inv_n)
    rho = (sigma2-mu*(1-mu)*mean_inv_n)/denom if denom>0 else 0.0
    rho = float(min(max(rho,1e-4),0.9)); K=(1-rho)/rho
    return dict(mu=float(mu), rho=rho, K=K, m_firms=m, N=float(N))

def fit_bt(ds, m_pseudo=3.0, iters=500):
    app_ids={}; res_ids={}
    A=[];B=[];Y=[]
    for af,rf,y in zip(ds.app_firms, ds.res_firms, ds.s):
        a = af[0] if af else "__无代理_申请人__"
        b = rf[0] if rf else "__无代理_被申请人__"
        if a not in app_ids: app_ids[a]=len(app_ids)
        if b not in res_ids: res_ids[b]=len(res_ids)
        A.append(app_ids[a]); B.append(res_ids[b]); Y.append(y)
    A=np.array(A);B=np.array(B);Y=np.array(Y); na=len(app_ids); nb=len(res_ids); n=na+nb
    ii=np.concatenate([A,na+B]); jj=np.concatenate([na+B,A]); yy=np.concatenate([Y,1-Y])
    s=np.ones(n); ll=[]
    for it in range(iters):
        den=np.bincount(ii,weights=1.0/(s[ii]+s[jj]),minlength=n)+m_pseudo/(s+1.0)
        win=np.bincount(ii,weights=yy,minlength=n)+0.5*m_pseudo
        s=np.sqrt(s*np.where(den>0,win/den,s)); s=s/np.exp(np.mean(np.log(s)))
        if it%50==0:
            p=s[ii]/(s[ii]+s[jj]); ll.append(float(np.sum(yy*np.log(np.clip(p,1e-9,1))+(1-yy)*np.log(np.clip(1-p,1e-9,1)))))
    p=s[ii]/(s[ii]+s[jj]); ll.append(float(np.sum(yy*np.log(np.clip(p,1e-9,1))+(1-yy)*np.log(np.clip(1-p,1e-9,1)))))
    inv_a={v:k for k,v in app_ids.items()}; inv_b={v:k for k,v in res_ids.items()}
    bt_app=pd.DataFrame({"firm":[inv_a[i] for i in range(na)],"bt_s":s[:na]})
    bt_res=pd.DataFrame({"firm":[inv_b[i] for i in range(nb)],"bt_s":s[na:]})
    return bt_app, bt_res, ll, app_ids.get("__无代理_申请人__"), res_ids.get("__无代理_被申请人__"), s

def wilson(k, n, z=1.96):
    p=np.clip(k/np.maximum(n,1e-9),0,1); d=1+z*z/n; c=p+z*z/(2*n)
    r=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return np.clip((c-r)/d,0,1), np.clip((c+r)/d,0,1)

def aggregate(ds, side, prior):
    L = long_side(ds, side)
    K = prior["K"]; mu = prior["mu"]
    agg = L.assign(sw=L.w*L.s).groupby("firm").agg(n=("w","sum"), score=("sw","sum"))
    out = L.merge(ds["outcome"], left_on="cid", right_index=True)
    if side=="app":
        out["ww"]=(out.outcome=="win")*out.w; out["wp"]=(out.outcome=="partial")*out.w; out["wl"]=(out.outcome=="loss")*out.w
    else:
        out["ww"]=(out.outcome=="loss")*out.w; out["wp"]=(out.outcome=="partial")*out.w; out["wl"]=(out.outcome=="win")*out.w
    agg = agg.join(out.groupby("firm").agg(win=("ww","sum"), partial=("wp","sum"), loss=("wl","sum")))
    agg["clients"] = L.groupby("firm").client.nunique()
    cl = L.groupby(["firm","client"]).w.sum().reset_index()
    cl["sh"]=cl.w/cl.groupby("firm").w.transform("sum")
    agg["hhi"] = cl.assign(h=cl.sh**2).groupby("firm").h.sum()
    agg["shrunk"] = (agg.score + mu*K)/(agg.n+K)
    agg["wr"] = agg.score/agg.n
    agg["wilson_lo"], agg["wilson_hi"] = wilson((agg.win+0.5*agg.partial).values, agg.n.values)
    # 对手强度：对手机构收缩得分；未委托对手用其真实基准
    base = prior["unrep_baseline"]
    strg = agg.shrunk
    rows=[]
    for firm, opp in zip(L.firm, L.opp):
        v = np.mean([strg.get(f, base) for f in opp]) if opp else base
        rows.append((firm,v))
    agg["opp_strength"] = pd.DataFrame(rows, columns=["f","v"]).groupby("f").v.mean()
    agg["opp_rep_rate"] = pd.DataFrame({"f":L.firm,"r":[1.0 if o else 0.0 for o in L.opp]}).groupby("f").r.mean()
    # 主要客户
    top = cl.sort_values("w", ascending=False).drop_duplicates("firm").set_index("firm")
    agg["top_client"] = top["client"]; agg["top_client_share"] = top["sh"]
    return agg, L
