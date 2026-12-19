from pathlib import Path
import pandas as pd,numpy as np,zipfile,io
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parent;r=p.parent
m=pd.read_csv(p/'manifest_input.csv'); m['original_label']=m.label_awal; m['label_awal']=m.label_consensus; m.to_csv(p/'manifest.csv',index=False)
s=m[m.label_awal!='Residu'].sort_values('ID_Foto').copy();assign={};total=np.zeros(5,int)
for label,g in s.groupby('label_awal'):
 sizes=g.groupby('physical_group').size();loads=np.zeros(5,int)
 for b in sorted(sizes.index,key=lambda x:(-sizes[x],x)):
  k=min(range(5),key=lambda k:(loads[k],total[k],k));assign[b]=k+1;loads[k]+=sizes[b];total[k]+=sizes[b]
assert s.groupby('physical_group').label_awal.nunique().max()==1; s['fold']=s.physical_group.map(assign);s.to_csv(p/'folds.csv',index=False);print(m.physical_group.nunique(),s.physical_group.nunique());print(pd.crosstab(s.fold,s.label_awal));pd.crosstab(s.fold,s.label_awal).to_csv(p/'fold_balance.csv')
labels=['Kardus','Kaca','Logam','Kertas','Plastik'];names=['cardboard','glass','metal','paper','plastic'];y=s.label_awal.map(labels.index).to_numpy();z=zipfile.ZipFile(r/'hasil_embedding.zip'); rows=[]; metrics=[]; cal=[]; bins=[]; coverage=[]; boot=[]; rng=np.random.default_rng(42)
# stratified cluster resampling, variable cluster sizes, fixed OOF predictions
weights=np.zeros((30000,len(s)),dtype=np.int16)
for label,g in s.groupby('label_awal'):
 groups=g.physical_group.unique(); counts=rng.multinomial(len(groups),np.ones(len(groups))/len(groups),size=len(weights));weights[:,np.flatnonzero(s.label_awal.to_numpy()==label)]=counts[:,pd.Index(groups).get_indexer(g.physical_group)]
def stats(pred):
 acc=weights@(pred==y).astype(float)/weights.sum(1);fs=[]
 for j in range(5):
  tp=weights@((pred==j)&(y==j)).astype(float);den=weights@((pred==j).astype(float)+(y==j).astype(float));fs.append(np.divide(2*tp,den,out=np.zeros_like(tp),where=den>0))
 return acc,np.mean(fs,axis=0)
with threadpool_limits(limits=1):
 for engine,classes in [('mobilenet',['cardboard','glass','metal','paper','plastic','trash']),('mae',['cardboard','food organics','glass','metal','miscellaneous trash','paper','plastic','textile trash','vegetation'])]:
  a0=np.load(io.BytesIO(z.read(f'linear_probe/results/{engine}_features.npz'))); ze=zipfile.ZipFile(r/'hasil_extra8.zip'); a1=np.load(io.BytesIO(ze.read(f'{engine}_extra8_features.npz'))); a={k:np.concatenate([a0[k],a1[k]]) for k in a0.files}; assert len(set(a['ID_Foto']))==208 and set(a['ID_Foto'])==set(s.ID_Foto); assert np.isfinite(a['X']).all() and np.isfinite(a['scores']).all(); ix=pd.Index(a['ID_Foto']).get_indexer(s.ID_Foto);assert min(ix)>=0 and np.array_equal(a['label'][ix],s.original_label) and np.array_equal(a['ID_Objek'][ix],s.ID_Objek);X=a['X'][ix];scores=a['scores'][ix];restricted=scores[:,[classes.index(n) for n in names]];restricted=restricted/restricted.sum(1,keepdims=True);preds={'native':np.array([names.index(classes[j]) if classes[j] in names else 5 for j in scores.argmax(1)]),'restricted':restricted.argmax(1)};probs={'native':scores.max(1),'restricted':restricted.max(1)};out=s[['ID_Foto','physical_group','fold','label_awal']].copy();out['engine']=engine
  for method,features in [('output_adapted',scores),('linear_probe',X)]:
   pp=np.zeros((len(s),5))
   for k in range(1,6):
    test=s.fold.to_numpy()==k;assert not set(s.physical_group[test])&set(s.physical_group[~test]);clf=LogisticRegression(C=1,max_iter=3000,random_state=42).fit(features[~test].astype(float),y[~test]);assert clf.n_iter_.max()<3000;pp[test]=clf.predict_proba(features[test]);np.savez_compressed(p/f'{engine}_{method}_{k}.npz',coef=clf.coef_,intercept=clf.intercept_,train_ids=s.ID_Foto[~test].to_numpy(dtype=str),test_ids=s.ID_Foto[test].to_numpy(dtype=str))
   preds[method]=pp.argmax(1);probs[method]=pp.max(1)
   for j,n in enumerate(names):out[method+'_'+n]=pp[:,j]
  st={}
  for method,pred in preds.items():
   out[method]=pred;conf=probs[method];out[method+'_confidence']=conf;ok=pred==y;acc=ok.mean();f=f1_score(y,pred,labels=range(5),average='macro');metrics.append([engine,method,acc,f]);st[method]=stats(pred);ece=0
   for b in range(10):
    mask=np.minimum((conf*10).astype(int),9)==b
    if mask.any():
     gap=abs(ok[mask].mean()-conf[mask].mean());ece+=mask.mean()*gap;bins.append([engine,method,b,mask.sum(),conf[mask].mean(),ok[mask].mean()])
   cal.append([engine,method,acc,conf.mean(),ece,np.mean((conf-ok)**2)])
   for t in sorted(set([0,.5,.6,.7,.8,.9,.95,1]+conf.tolist())):
    mask=conf>=t;coverage.append([engine,method,t,mask.mean(),ok[mask].mean() if mask.any() else np.nan])
  for method in preds:
   for base in ['native','restricted','output_adapted']:
    if method==base:continue
    for j,metric in enumerate(['accuracy','macro_f1']):
     delta=st[method][j]-st[base][j];boot.append([engine,method,base,metric,*np.quantile(delta,[.025,.975])])
  rows.append(out)
for name,data,cols in [('metrics',metrics,['engine','method','accuracy','macro_f1']),('calibration',cal,['engine','method','accuracy','mean_confidence','ece','binary_brier']),('bins',bins,['engine','method','bin','n','confidence','accuracy']),('coverage',coverage,['engine','method','threshold','coverage','accuracy']),('bootstrap',boot,['engine','method','baseline','metric','ci_low','ci_high'])]:pd.DataFrame(data,columns=cols).to_csv(p/(name+'.csv'),index=False)
pd.concat(rows).to_csv(p/'oof.csv',index=False);print(metrics)
