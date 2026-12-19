from pathlib import Path
import pandas as pd,numpy as np
from scipy.stats import binomtest
p=Path(__file__).resolve().parent
x=pd.read_csv(p.parent/'BISA_FinalIdentity/oof.csv'); a=x[x.engine=='mobilenet'].sort_values('ID_Foto'); b=x[x.engine=='mae'].sort_values('ID_Foto'); assert a.ID_Foto.tolist()==b.ID_Foto.tolist() and a.physical_group.tolist()==b.physical_group.tolist() and a.label_awal.tolist()==b.label_awal.tolist(); y=a.label_awal.map(['Kardus','Kaca','Logam','Kertas','Plastik'].index).to_numpy(); rng=np.random.default_rng(42); w=np.zeros((30000,len(a)),dtype=np.int16)
for label in a.label_awal.unique():
 ix=np.flatnonzero(a.label_awal.to_numpy()==label); g=a.physical_group.to_numpy()[ix]; u=np.unique(g); w[:,ix]=rng.multinomial(len(u),np.ones(len(u))/len(u),size=len(w))[:,np.searchsorted(u,g)]
def stats(pred):
 acc=w@(pred==y).astype(float)/w.sum(1); f=[]; point=[]
 for j in range(5):
  tp=((pred==j)&(y==j)).astype(float); den=(pred==j).astype(float)+(y==j).astype(float); d=w@den; f.append(np.divide(2*(w@tp),d,out=np.zeros_like(d),where=d>0));point.append(2*tp.sum()/den.sum())
 return [(pred==y).mean(),np.mean(point)], [acc,np.mean(f,axis=0)]
rows=[]; mc=[]
for method in ['native','restricted','output_adapted','linear_probe']:
 pa=a[method].to_numpy();pb=b[method].to_numpy(); sa,ba=stats(pa);sb,bb=stats(pb)
 for j,metric in enumerate(['accuracy','macro_f1']):
  for name,est,dist in [('mobilenet',sa[j],ba[j]),('mae',sb[j],bb[j]),('mobilenet_minus_mae',sa[j]-sb[j],ba[j]-bb[j])]:rows.append([method,metric,name,est,*np.quantile(dist,[.025,.975])])
 ca=pa==y;cb=pb==y;n1=int((ca&~cb).sum());n2=int((~ca&cb).sum());mc.append([method,int((ca&cb).sum()),n1,n2,int((~ca&~cb).sum()),binomtest(n1,n1+n2).pvalue if n1+n2 else 1])
pd.DataFrame(rows,columns=['method','metric','contrast','estimate','ci_low','ci_high']).to_csv(p/'paired_ci.csv',index=False);pd.DataFrame(mc,columns=['method','both_correct','mobile_only','mae_only','both_wrong','image_level_p']).to_csv(p/'mcnemar.csv',index=False)
print(pd.read_csv(p/'paired_ci.csv').to_string(index=False));print('groups',a.physical_group.nunique())
