import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import json,pathlib,time,platform,hashlib,warnings,sys
import numpy as np,scipy,sklearn
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score,roc_auc_score,precision_score,recall_score,f1_score
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits
threadpool_limits(1)
R=pathlib.Path(__file__).parent;P=json.loads((R/'protocol.json').read_text());O=R/'outputs';O.mkdir(exist_ok=True)
records=[];splits=[]
def ctx(x):
 c=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
 t=np.arange(16,len(x));return np.hstack([x[t-1],(c[t]-c[t-4])/4,(c[t]-c[t-16])/16]),x[t]
def tail(ref,x):
 return -np.log((1+len(ref)-np.searchsorted(np.sort(ref),x,side='left'))/(len(ref)+1))
def score_res(a,b,t):
 scale=np.maximum(np.median(a,axis=0),.01);aa=a/scale;bb=b/scale;tt=t/scale
 agg=lambda x,k:np.sort(x,axis=1)[:,-k:].mean(1)
 out={}
 for name,k in [('mean',38),('max',1),('top4',4)]:out[name]=(agg(bb,k),agg(tt,k))
 fb=[];ft=[];rb=[];rt=[]
 for k in P['breadths']:
  ar=agg(aa,k);br=agg(bb,k);tr=agg(tt,k);fb.append(tail(ar,br));ft.append(tail(ar,tr));rb.append(br);rt.append(tr)
 out['fusion']=(np.max(fb,axis=0),np.max(ft,axis=0));out['raw_fusion']=(np.max(rb,axis=0),np.max(rt,axis=0))
 return out

def assess(m,seed,name,cal,s,y,fit_s,infer_s):
 for q in [.975,.99,.995]:
  th=float(np.quantile(cal,q,method='higher'));pred=s>th;normal=y==0
  starts=np.where(np.diff(np.r_[0,y,0])==1)[0];ends=np.where(np.diff(np.r_[0,y,0])==-1)[0]
  delays=[int(np.where(pred[a:b])[0][0]) for a,b in zip(starts,ends) if pred[a:b].any()]
  rec=dict(machine=m,seed=seed,method=name,q=q,AP=float(average_precision_score(y,s)),AUROC=float(roc_auc_score(y,s)),F1=float(f1_score(y,pred,zero_division=0)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),FPR=float(pred[normal].mean()),threshold=th,events=len(starts),events_hit=len(delays),event_recall=len(delays)/len(starts),median_detected_delay=float(np.median(delays)) if delays else None,fit_seconds=fit_s,score_seconds=infer_s,n=len(y))
  records.append(rec)
 np.savez_compressed(O/f'{m}_{seed}_{name}.npz',labels=y,score=s,calibration=cal)

for m in P['machines']:
 tr=np.loadtxt(R/'data'/f'{m}_train.txt',delimiter=',');te=np.loadtxt(R/'data'/f'{m}_test.txt',delimiter=',');lab=np.loadtxt(R/'data'/f'{m}_test_label.txt',delimiter=',').astype(int)
 assert tr.shape[1]==te.shape[1]==38 and len(te)==len(lab) and np.isfinite(tr).all() and np.isfinite(te).all()
 n=len(tr);i=int(.6*n);j=int(.8*n);med=np.median(tr[:i],axis=0);iq=np.maximum(np.quantile(tr[:i],.75,axis=0)-np.quantile(tr[:i],.25,axis=0),.001)
 z=np.clip((tr-med)/iq,-20,20);v=np.clip((te-med)/iq,-20,20)
 xf,yf=ctx(z[:i]);xa,ya=ctx(z[i:j]);xb,yb=ctx(z[j:]);xt,yt=ctx(v);y=lab[16:]
 splits.append(dict(machine=m,source_train=n,fit_raw=i,calA_raw=j-i,calB_raw=n-j,fit=len(yf),calA=len(ya),calB=len(yb),source_test=len(te),test=len(y),positive=int(y.sum()),events=int(np.sum(np.diff(np.r_[0,y])==1)),missing=0,constant_fit_columns=int((np.ptp(tr[:i],axis=0)==0).sum()),test_clipped_cells=int((np.abs((te-med)/iq)>20).sum())))
 for seed in P['seeds']:
  for kind in ['predictor','autoencoder']:
   model=MLPRegressor(hidden_layer_sizes=(64,16,64),activation='relu',solver='adam',alpha=.0001,batch_size=256,learning_rate_init=.001,max_iter=25,shuffle=False,random_state=seed,tol=0,n_iter_no_change=100,early_stopping=False)
   t0=time.perf_counter()
   with warnings.catch_warnings(record=True) as ww:
    warnings.simplefilter('always');model.fit(xf if kind=='predictor' else yf,yf)
   fit=time.perf_counter()-t0;t0=time.perf_counter()
   a=np.abs(ya-model.predict(xa if kind=='predictor' else ya));b=np.abs(yb-model.predict(xb if kind=='predictor' else yb));t=np.abs(yt-model.predict(xt if kind=='predictor' else yt));ss=score_res(a,b,t);infer=time.perf_counter()-t0
   for name,(cal,s) in ss.items():
    if kind=='predictor' or name=='fusion':assess(m,seed,name if kind=='predictor' else 'AE_fusion',cal,s,y,fit,infer)
   (O/f'{m}_{seed}_{kind}_training.json').write_text(json.dumps(dict(loss=model.loss_curve_,n_iter=model.n_iter_,warnings=[str(w.message) for w in ww],fit_seconds=fit)))
   if seed==11 and kind=='predictor':np.savez_compressed(O/f'{m}_residuals.npz',a=a,b=b,t=t,labels=y)
  t0=time.perf_counter();ifor=IsolationForest(n_estimators=100,max_samples=256,random_state=seed,n_jobs=1).fit(yf);ft=time.perf_counter()-t0;t0=time.perf_counter();b=-ifor.score_samples(yb);t=-ifor.score_samples(yt);it=time.perf_counter()-t0;assess(m,seed,'IF',b,t,y,ft,it)
  print(m,seed,'complete',flush=True)
 t0=time.perf_counter();pca=PCA(n_components=16,svd_solver='full').fit(yf);ft=time.perf_counter()-t0;t0=time.perf_counter()
 a=np.abs(ya-pca.inverse_transform(pca.transform(ya)));b=np.abs(yb-pca.inverse_transform(pca.transform(yb)));t=np.abs(yt-pca.inverse_transform(pca.transform(yt)));ss=score_res(a,b,t)['mean'];it=time.perf_counter()-t0;assess(m,0,'PCA',*ss,y,ft,it)
 t0=time.perf_counter();ss=score_res(np.abs(ya-xa[:,:38]),np.abs(yb-xb[:,:38]),np.abs(yt-xt[:,:38]))['mean'];it=time.perf_counter()-t0;assess(m,0,'persistence',*ss,y,0,it)
 (O/'metrics.json').write_text(json.dumps(records,indent=2));(O/'splits.json').write_text(json.dumps(splits,indent=2))
env=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,platform=platform.platform(),cpu=platform.processor(),protocol_sha256=hashlib.sha256((R/'protocol.json').read_bytes()).hexdigest(),gpu_used=False)
(O/'environment.json').write_text(json.dumps(env,indent=2));print('DONE',flush=True)
