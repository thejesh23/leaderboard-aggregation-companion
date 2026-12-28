"""Idea 4004 pilot: held-out selection regret and rank reversal for ten aggregation rules.

Input: data/contents.parquet, the open-llm-leaderboard/contents table (revision 9c09a7c), from
https://huggingface.co/api/datasets/open-llm-leaderboard/contents/parquet/default/train/0.parquet
Needs numpy, pandas, pyarrow. Runs in about a minute. Exploratory: sets hypotheses only.
"""
import numpy as np, pandas as pd, time
t0=time.time(); rng=np.random.default_rng(1)
B=["IFEval","BBH","MATH Lvl 5","GPQA","MUSR","MMLU-PRO"]
d=pd.read_parquet("data/contents.parquet"); d=d[~d.Flagged].dropna(subset=B).drop_duplicates("fullname").reset_index(drop=True)
fam=d["Base Model"].fillna("").replace("",np.nan).fillna(d.fullname); X=d[B].to_numpy(float)
G=[np.array(v) for v in d.groupby(fam).indices.values()]; print("models",len(d),"base-model groups",len(G),"official",int(d["Official Providers"].sum()))
rng.shuffle(G); A=np.array([rng.choice(g) for g in G[:50]]); G=G[50:]   # anchor panel: 50 groups, never evaluated
m,n=20,3000
P=np.stack([[rng.choice(G[i]) for i in rng.choice(len(G),m,replace=False)] for _ in range(n)])  # one model per base group
Y=X[P]; XA=X[A]
def rk(a): # average ranks along axis 1
    return (a[:,:,None]>a[:,None]).sum(2)+.5*(a[:,:,None]==a[:,None]).sum(2)
def rules(Z,ZA):
    k=Z.shape[2]; sd=Z.std(1,keepdims=True); r=np.ptp(Z,1)[:,None]
    N=Z/(np.sqrt((Z**2).sum(1,keepdims=True))+1e-12)
    pp=np.sqrt(((N-N.max(1,keepdims=True))**2).sum(2)); nn=np.sqrt(((N-N.min(1,keepdims=True))**2).sum(2))
    a=Z.mean(1,keepdims=True)+1e-9; pd_=(np.maximum(0,Z-a)/a).mean(2); nd=(np.maximum(0,a-Z)/a).mean(2)
    w=(Z[:,:,None]>Z[:,None]).sum(3); g=(Z.max(1,keepdims=True)-Z)/np.where(r>0,r,1)/k
    f=lambda v:(v-v.min(1,keepdims=True))/(np.ptp(v,1)[:,None]+1e-12)
    return {"mean":Z.mean(2),"geometric":np.log(Z+1).mean(2),"zscore":((Z-Z.mean(1,keepdims=True))/np.where(sd>0,sd,1)).mean(2),
      "borda":np.stack([rk(Z[:,:,j]) for j in range(k)],2).mean(2),"copeland":np.sign(w-w.transpose(0,2,1)).sum(2).astype(float),
      "topsis":nn/(pp+nn+1e-12),"edas":(pd_/(pd_.max(1,keepdims=True)+1e-12)+1-nd/(nd.max(1,keepdims=True)+1e-12))/2,"vikor":-(f(g.sum(2))+f(g.max(2)))/2,
      "anchor-z":((Z-ZA.mean(0))/ZA.std(0)).mean(2),"anchor-pct":np.stack([(Z[:,:,j,None]>ZA[:,j]).mean(2)+.5*(Z[:,:,j,None]==ZA[:,j]).mean(2) for j in range(k)],2).mean(2)}
rho={};reg={}
for h in range(6):
    y=Y[:,:,h]; ry=rk(y); keep=[j for j in range(6) if j!=h]
    for name,s in rules(Y[:,:,keep],XA[:,keep]).items():
        s=np.round(s,9); rs=rk(s); a=rs-rs.mean(1,keepdims=True); b=ry-ry.mean(1,keepdims=True)
        rho.setdefault(name,[]).append((a*b).sum(1)/np.sqrt((a**2).sum(1)*(b**2).sum(1)))
        t=(s==s.max(1,keepdims=True)); reg.setdefault(name,[]).append(y.max(1)-(y*t).sum(1)/t.sum(1))
full=rules(Y,XA); rv={}
for q in range(4):  # drop one random model that is not the rule's winner
    for name,s in full.items():
        s=np.round(s,9); win=s.argmax(1); j=(win+1+rng.integers(0,m-1,n))%m
        k=np.array([np.delete(np.arange(m),x) for x in j]); s2=np.round(rules(np.take_along_axis(Y,k[:,:,None],1),XA)[name],9) if name in("zscore","borda","copeland","topsis","edas","vikor") else np.take_along_axis(s,k,1)
        s1=np.take_along_axis(s,k,1); p=((s1[:,:,None]>s1[:,None])&(s2[:,:,None]<s2[:,None])).any((1,2)); rv.setdefault(name,[]).append(p.mean()*100)
print("%-11s %6s %18s %4s | %6s %18s %4s | %5s"%("rule","rho","diff vs mean(se)","won","regret","diff vs mean(se)","won","rev%"))
for k in rho:
    r=np.array(rho[k]);g=np.array(reg[k]); dr=r-np.array(rho["mean"]);dg=g-np.array(reg["mean"]); se=lambda D:D.mean(0).std()/n**.5
    print("%-11s %6.3f   %+.3f (%.3f)    %d/6 | %6.2f   %+.2f (%.2f)    %d/6 | %5.1f"%(k,np.nanmean(r),np.nanmean(dr),se(np.nan_to_num(dr)),(np.nanmean(dr,1)>0).sum(),g.mean(),dg.mean(),se(dg),(dg.mean(1)<0).sum(),np.mean(rv[k])))
print("per held-out benchmark, regret diff (points):",B)
for k in rho:
    if k!="mean": print("  %-11s"%k,np.round((np.array(reg[k])-np.array(reg["mean"])).mean(1),2))
print("%.0fs"%(time.time()-t0))
