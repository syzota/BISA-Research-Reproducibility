from pathlib import Path
import pandas as pd,numpy as np,zipfile,io
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits
p=Path(__file__).resolve().parent;r=p.parent
s=pd.read_csv(p/'folds.csv').sort_values('ID_Foto'); labels=['Kardus','Kaca','Logam','Kertas','Plastik']; y=s.label_awal.map(labels.index).to_numpy();g=s.physical_group.to_numpy();rows=[];folds=[]
with threadpool_limits(limits=1):
 for seed in range(42,62):
  splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=seed).split(s,y,g))
  for k,(tr,te) in enumerate(splits,1):
   assert not set(g[tr])&set(g[te]);assert len(set(y[tr]))==5
   folds.extend((seed,k,i) for i in s.ID_Foto.iloc[te])
  for engine in ['mobilenet','mae']:
   with zipfile.ZipFile(r/'hasil_embedding.zip') as z,zipfile.ZipFile(r/'hasil_extra8.zip') as e:
    a=np.load(io.BytesIO(z.read(f'linear_probe/results/{engine}_features.npz')));b=np.load(io.BytesIO(e.read(f'{engine}_extra8_features.npz')));ids=np.concatenate([a['ID_Foto'],b['ID_Foto']]);ix=pd.Index(ids).get_indexer(s.ID_Foto);assert len(set(ids))==208 and min(ix)>=0
    for method,key in [('output_adapted','scores'),('linear_probe','X')]:
     X=np.concatenate([a[key],b[key]])[ix].astype(float);pred=np.full(len(y),-1)
     for tr,te in splits:
      model=LogisticRegression(C=1,max_iter=3000,random_state=42).fit(X[tr],y[tr]);assert model.n_iter_.max()<3000;pred[te]=model.predict(X[te])
     assert min(pred)>=0;rows.append([seed,engine,method,(pred==y).mean(),f1_score(y,pred,labels=range(5),average='macro')])
d=pd.DataFrame(rows,columns=['seed','engine','method','accuracy','macro_f1']);d.to_csv(p/'repeated.csv',index=False);pd.DataFrame(folds,columns=['seed','fold','ID_Foto']).to_csv(p/'repeated_folds.csv',index=False);summary=d.groupby(['engine','method'])[['accuracy','macro_f1']].agg(['mean','std','min','max']);summary.to_csv(p/'repeated_summary.csv');print(summary.to_string())
