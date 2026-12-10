"""Shared data I/O and evaluation; importing this module never trains a model."""
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(os.environ.get('SOSS_REVISION_OUT',str(ROOT/'_first_revision_archive/outputs/revision_experiments_20261112')))
os.environ.setdefault('HF_HOME',str(ROOT/'model_cache'))
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/soss-mpl')
import argparse, copy, csv, hashlib, json, math, random, re, time
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (roc_auc_score,average_precision_score,brier_score_loss,precision_recall_curve,
                            log_loss,precision_recall_fscore_support,confusion_matrix)

SEED=20261112
def load(name):return json.loads((OUT/name).read_text())

def save(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)

def texts(rows):return [(r['TI']+' '+r['AB']).strip() for r in rows]

def stable_key(r):return r['doi'] or re.sub(r'\W+','',r['TI'].lower())

def local_model(name):
    cache_name='models--'+name.replace('/','--')
    bases=[ROOT/'model_cache/hub'/cache_name/'snapshots',
           OUT/'model_cache/hub'/cache_name/'snapshots']
    for base in bases:
        if base.exists():
            dirs=sorted(d for d in base.iterdir() if d.is_dir())
            if dirs:return str(dirs[-1])
    raise FileNotFoundError(f'Local pretrained weights not found for {name}')

def init_torch():
    import torch
    torch.set_num_threads(2)
    return torch

def ensure_minilm_embeddings(case,rows):
    """Frozen title/abstract features shared by SBERT+LR and GraphSAGE."""
    destination=OUT/f'{case}_minilm_documents.npy'
    if destination.exists():
        vectors=np.load(destination)
        if vectors.shape!=(len(rows),384):
            raise ValueError('MiniLM embedding dimensions do not match the frozen dataset')
        return vectors
    init_torch()
    from sentence_transformers import SentenceTransformer
    model_name='sentence-transformers/all-MiniLM-L6-v2'
    encoder=SentenceTransformer(local_model(model_name),device='cpu')
    encoder.max_seq_length=256
    print(f'Encoding {len(rows)} {case} title–abstract records with frozen MiniLM...',flush=True)
    vectors=encoder.encode(texts(rows),batch_size=32,normalize_embeddings=True,show_progress_bar=True)
    np.save(destination,vectors)
    print('MiniLM embeddings saved:',destination,flush=True)
    return vectors

def threshold_f1(y,p):
    pr,rc,ts=precision_recall_curve(y,p);f=2*pr[:-1]*rc[:-1]/np.maximum(pr[:-1]+rc[:-1],1e-15)
    return float(ts[np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-14))[-1]])

def recall_threshold(y,p,target):
    pos=np.sort(p[y==1])[::-1];return float(pos[math.ceil(target*len(pos))-1])

def ece(y,p):
    total=0.
    for j in range(10):
        m=(p>=j/10)&((p<(j+1)/10) if j<9 else p<=1)
        if m.any():total+=m.mean()*abs(y[m].mean()-p[m].mean())
    return float(total)

def ranking_work(y,p,target):
    # Threshold-based treatment of ties: screen all records sharing boundary score.
    goal=math.ceil(target*int(y.sum()));seen=0;k=0
    for score in np.unique(p)[::-1]:
        m=p==score;k+=int(m.sum());seen+=int(y[m].sum())
        if seen>=goal:break
    return 1-k/len(y),target-k/len(y)

def metrics(y,p,t):
    p=np.asarray(p,float);pred=p>=t
    prec,rec,f,_=precision_recall_fscore_support(y,pred,average='binary',zero_division=0)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    d={'n':len(y),'positive':int(y.sum()),'precision':float(prec),'recall':float(rec),'f1':float(f),
       'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),
       'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1])),
       'mae':float(np.mean(abs(y-p))),'mae_pos':float(np.mean(1-p[y==1])),
       'mae_neg':float(np.mean(p[y==0])),'balanced_mae':float((np.mean(1-p[y==1])+np.mean(p[y==0]))/2),
       'ece_10_bins':ece(y,p),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),'threshold':float(t)}
    for target in [.95,.99]:
        savings,wss=ranking_work(y,p,target);d[f'ranking_savings_at_{target}']=savings;d[f'wss_at_{target}']=wss
    for th in [.5,.6]:
        a,b,c,_=precision_recall_fscore_support(y,p>=th,average='binary',zero_division=0)
        d.update({f'precision_at_{th}':float(a),f'recall_at_{th}':float(b),f'f1_at_{th}':float(c)})
    return d

def paths(case,fold,name):return OUT/'runs'/case/f'fold_{fold:02d}'/f'{name}.json'

def done(case,fold,name):return paths(case,fold,name).exists()

def record(case,s,name,rows,pv,pt,metadata=None,ranking=None):
    if done(case,s['fold'],name):return
    y=np.array([r['class'] for r in rows]);va=np.array(s['val']);te=np.array(s['test']);pv=np.asarray(pv);pt=np.asarray(pt)
    th=threshold_f1(y[va],pv);m=metrics(y[te],pt,th)
    for target in [.95,.99]:
        t=recall_threshold(y[va],pv,target);m[f'val_recall_threshold_{target}']=t
        m[f'test_recall_at_val_target_{target}']=float(np.mean(pt[y[te]==1]>=t))
        m[f'test_excluded_fraction_at_val_target_{target}']=float(np.mean(pt<t))
    obj={'case':case,'fold':s['fold'],'repeat':s['repeat'],'model':name,'metrics':m,'metadata':metadata or {},
         'test':[{'id':rows[i]['id'],'DI':rows[i]['doi'],'y':int(y[i]),'p':float(p),'prediction':int(p>=th)} for i,p in zip(te,pt)]}
    save(str(paths(case,s['fold'],name).relative_to(OUT)),obj)
    print(case,s['fold'],name,'Brier',round(m['brier'],4),'AP',round(m['average_precision'],4),flush=True)

def sigmoid_calibrate(pv,pt,yval):
    xv=logit(np.clip(pv,1e-6,1-1e-6)).reshape(-1,1);xt=logit(np.clip(pt,1e-6,1-1e-6)).reshape(-1,1)
    cal=LogisticRegression(C=1.,max_iter=1000).fit(xv,yval)
    return cal.predict_proba(xv)[:,1],cal.predict_proba(xt)[:,1]

def record_both(case,s,name,rows,pv,pt,meta=None):
    """Compatibility name: save native results only, as requested by the user."""
    record(case,s,name,rows,pv,pt,meta)


def fit_lr(X,y,tr,va,weight):
    best=None
    for c in [.05,1.,10.]:
        model=LogisticRegression(C=c,class_weight='balanced' if weight else None,max_iter=2000).fit(X[tr],y[tr]);pv=model.predict_proba(X[va])[:,1]
        score=average_precision_score(y[va],pv)
        if best is None or score>best[0]:best=(score,model,c)
    return best[1],best[2]

def case_data(case_filter=None):
    data=load("evaluation_datasets.json")
    return {k:v for k,v in data.items() if case_filter is None or k==case_filter}
