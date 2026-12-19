from pathlib import Path
import pandas as pd,numpy as np,hashlib
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,precision_recall_fscore_support
from scipy.stats import wilcoxon
import sys
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent.parent; out=Path(__file__).parent
f=root/'BISA_FinalIdentity'; master=root/'BISA_Master_Final'; m=pd.read_csv(f/'manifest.csv'); o=pd.read_csv(f/'oof.csv'); folds=pd.read_csv(f/'folds.csv'); r=pd.read_csv(root/'runs(1).csv'); assert hashlib.sha256((root/'runs(1).csv').read_bytes()).hexdigest()=='d69bd64a1caf5343288e12feaa09bef29f42da2ff531e39dcff14aa5ff2c9c74'
assert len(m)==240 and m.ID_Foto.nunique()==240 and m.SHA256_Foto.nunique()==240
assert len(folds)==208 and folds.physical_group.nunique()==51 and folds.groupby('physical_group').fold.nunique().max()==1
assert len(o)==416 and not o.duplicated(['engine','ID_Foto']).any()
assert len(r)==2160 and not r.duplicated(['variant','repeat','ID_Foto']).any(); assert r.merge(m,on='ID_Foto').eval('sha256 == SHA256_Foto').all()
classes=['Kardus','Kaca','Logam','Kertas','Plastik']; names=['Cardboard','Glass','Metal','Paper','Plastic','Outside_5']; metrics=pd.read_csv(f/'metrics.csv'); cal=pd.read_csv(f/'calibration.csv'); checks=[]
for _,a in metrics.iterrows():
 g=o[o.engine==a.engine]; y=g.label_awal.map(dict(zip(classes,range(5)))); assert y.notna().all(); p=g[a.method]; c=g[a.method+'_confidence']; ok=(y==p); acc=ok.mean(); mf=f1_score(y,p,labels=range(5),average='macro'); assert np.allclose([acc,mf],[a.accuracy,a.macro_f1]); cm=confusion_matrix(y,p,labels=range(6))[:5,:]; old=pd.read_csv(master/f'confusion_{a.engine}_{a.method}.csv',index_col=0); assert np.array_equal(cm[:,:old.shape[1]],old.values); bins=np.minimum((c*10).astype(int),9); ece=sum(len(v)/len(g)*abs(ok.loc[v.index].mean()-v.mean()) for _,v in c.groupby(bins)); z=cal[(cal.engine==a.engine)&(cal.method==a.method)].iloc[0]; assert np.allclose([ece,((c-ok.astype(int))**2).mean()],[z.ece,z.binary_brier]); checks.append([a.engine,a.method,acc,mf,ece])
pd.DataFrame(checks,columns=['engine','method','accuracy','macro_f1','ece']).to_csv(out/'verified_metrics.csv',index=False)
# unstratified physical-cluster bootstrap, all 240 photos; preserve all variants/repeats and variable cluster sizes
j=r.merge(m[['ID_Foto','physical_group']],on='ID_Foto',validate='many_to_one'); p=j.groupby(['physical_group','variant']).http_ms.agg(['sum','count']).unstack(); variants=['original','pillow','mae']; sums=p['sum'][variants].values; counts=p['count'][variants].values; n=len(p); rng=np.random.default_rng(42); w=rng.multinomial(n,np.ones(n)/n,size=30000); b=(w@sums)/(w@counts); est=sums.sum(0)/counts.sum(0)
def transform(x): return np.column_stack([x,x[:,0]-x[:,1],x[:,0]/x[:,1],100*(1-x[:,1]/x[:,0])])
v=transform(b); e=transform(est[None,:])[0]; lo,hi=np.quantile(v,[.025,.975],axis=0); result=pd.DataFrame({'metric':['original_mean_ms','pillow_mean_ms','mae_mean_ms','original_minus_pillow_ms','speedup_ratio_of_means','reduction_percent'],'estimate':e,'ci_low':lo,'ci_high':hi}); result.to_csv(out/'http_bootstrap_physical.csv',index=False); means=sums/counts; test=wilcoxon(means[:,0],means[:,1]); print(result.to_string(index=False)); print('groups',n,'improved',sum(means[:,0]>means[:,1]),'wilcoxon',test); print('8 metrics, confusion matrices and calibration verified'); (out/'verification.txt').write_text(f'240 images; 208 shared; 51 shared physical groups; {n} all-image groups; 2160 requests; 8 metric/confusion/calibration checks passed; Wilcoxon W={test.statistic}, p={test.pvalue}; improved={sum(means[:,0]>means[:,1])}/{n}\n')
