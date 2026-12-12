import numpy as np, pandas as pd, torch, torch.nn.functional as F, time, json
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, accuracy_score, classification_report
t00=time.time(); D="cuda"; K=7
m=pd.read_csv("outputs/clean_manifest.csv")
dev=m[m.split_local.isin(["train","val"])].reset_index(drop=True); test=m[m.split_local=="test"].reset_index(drop=True); hid=m[m.split_local=="hidden"].reset_index(drop=True)
yd=dev.label.astype(int).values; yt=test.label.astype(int).values
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=42).split(dev,yd,groups=dev.dup_group))
mf=lambda y,p: f1_score(y,p,labels=range(K),average="macro",zero_division=0)
def fit(X,y,C):
    mu,sd=X.mean(0,keepdim=True),X.std(0,keepdim=True)+1e-6; Xs=(X-mu)/sd
    cnt=torch.bincount(y,minlength=K).float(); sw=(len(y)/(K*cnt.clamp(min=1)))[y]
    W=torch.zeros(X.shape[1],K,device=D,requires_grad=True); b=torch.zeros(K,device=D,requires_grad=True)
    opt=torch.optim.LBFGS([W,b],lr=1,max_iter=300,history_size=20,line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad(); l=(sw*F.cross_entropy(Xs@W+b,y,reduction="none")).mean()+0.5*(W**2).sum()/(C*len(y)); l.backward(); return l
    opt.step(cl); W_,b_=W.detach(),b.detach()
    return lambda Q: torch.softmax(((Q-mu)/sd)@W_+b_,1)
def proba(f,X): return f(X.reshape(-1,X.shape[-1])).reshape(len(X),X.shape[1],K).mean(1).cpu().numpy()
FE={}
for key in ["vitg14_448","vitl14_448","vitg14_224","vitb14_448"]:
    f=np.load(f"outputs/features/dinov2_{key}.npz"); FE[key]=torch.from_numpy(np.concatenate([f["cls"],f["mean"]],-1)).to(D)
res={}
for key,X in FE.items():
    for C in [0.03,0.3]:
        oof=np.zeros((len(dev),K)); Xd=X[dev.cache_index.values]
        for tr,va in folds: oof[va]=proba(fit(Xd[tr,0],torch.as_tensor(yd[tr],device=D),C),Xd[va])
        res[(key,C)]=oof; print(f"{key} C={C}: CV Macro-F1 {mf(yd,oof.argmax(1)):.4f}  ({time.time()-t00:.0f}s)",flush=True)
best={}
for (key,C),o in res.items():
    if key not in best or mf(yd,o.argmax(1))>mf(yd,res[(key,best[key])].argmax(1)): best[key]=C
order=sorted(best,key=lambda k:-mf(yd,res[(k,best[k])].argmax(1)))
chosen=[order[0]]; cur=mf(yd,res[(order[0],best[order[0]])].argmax(1))
for k in order[1:]:
    f=mf(yd,np.mean([res[(c,best[c])] for c in chosen+[k]],0).argmax(1))
    if f>cur+1e-4: chosen.append(k); cur=f
print("FINAL:",[(k,best[k]) for k in chosen],"CV Macro-F1",round(cur,4),flush=True)
Pt=np.zeros((len(test),K)); Ph=np.zeros((len(hid),K))
for k in chosen:
    X=FE[k]; f=fit(X[dev.cache_index.values,0],torch.as_tensor(yd,device=D),best[k])
    Pt+=proba(f,X[test.cache_index.values])/len(chosen); Ph+=proba(f,X[hid.cache_index.values])/len(chosen)
pt=Pt.argmax(1); print(f"TEST Macro-F1 {mf(yt,pt):.4f}  acc {accuracy_score(yt,pt):.4f}",flush=True)
print(classification_report(yt,pt,digits=3))
# final submission model: refit on ALL labeled data (dev+test) for max data
al=pd.concat([dev,test]).reset_index(drop=True); ya=al.label.astype(int).values; Ph2=np.zeros((len(hid),K))
for k in chosen:
    X=FE[k]; f=fit(X[al.cache_index.values,0],torch.as_tensor(ya,device=D),best[k]); Ph2+=proba(f,X[hid.cache_index.values])/len(chosen)
sub=pd.DataFrame({"image_id":hid.image_id,"prediction":Ph2.argmax(1)}); sub.to_csv("outputs/submissions/submission_quick_dinov2.csv",index=False)
json.dump({"chosen":[[k,best[k]] for k in chosen],"cv":cur,"test_f1":mf(yt,pt),"test_acc":accuracy_score(yt,pt)},open("outputs/quick_results.json","w"),indent=1)
print("saved submission",len(sub),"rows; total",round(time.time()-t00),"s")
