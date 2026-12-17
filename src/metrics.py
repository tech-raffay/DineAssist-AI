"""M3: shared evaluation, useful unchanged for the custom Lab 4 architecture."""
import time
import numpy as np
import torch
from sklearn.metrics import (accuracy_score,precision_recall_fscore_support,roc_auc_score,average_precision_score,confusion_matrix,classification_report)
from sklearn.preprocessing import label_binarize

def evaluate(model,loader,device):
    model.eval(); ys=[]; ps=[]; total=0.; n=0
    with torch.inference_mode():
        for ids,mask,y in loader:
            logits=model(ids.to(device),mask.to(device)); target=y.to(device)
            total+=torch.nn.functional.cross_entropy(logits,target,reduction='sum').item(); n+=len(y)
            ps.append(logits.float().softmax(-1).cpu().numpy()); ys.append(y.numpy())
    return np.concatenate(ys),np.concatenate(ps),total/n

def scores(y,prob):
    pred=prob.argmax(1); labels=np.arange(prob.shape[1]); result={'accuracy':accuracy_score(y,pred)}
    for avg in ('macro','weighted'):
        p,r,f,_=precision_recall_fscore_support(y,pred,labels=labels,average=avg,zero_division=0)
        result.update({f'{avg}_precision':p,f'{avg}_recall':r,f'{avg}_f1':f})
    hot=label_binarize(y,classes=labels)
    if len(labels)==2: hot=np.column_stack([1-hot[:,0],hot[:,0]])
    result['roc_auc_macro_ovr']=roc_auc_score(hot,prob,average='macro')
    result['pr_auc_macro_ap']=average_precision_score(hot,prob,average='macro')
    return {k:float(v) for k,v in result.items()}

def latency(model,loader,device,count=80):
    model.eval(); times=[]
    sync=lambda: torch.cuda.synchronize() if device.type=='cuda' else None
    with torch.inference_mode():
        for ids,mask,_ in loader:
            for i in range(len(ids)):
                a=ids[i:i+1].to(device); b=mask[i:i+1].to(device)
                if not times:
                    for _ in range(10): model(a,b)
                sync(); t=time.perf_counter(); model(a,b); sync(); times.append((time.perf_counter()-t)*1000)
                if len(times)>=count: return float(np.mean(times)),float(np.percentile(times,95))
    return float(np.mean(times)),float(np.percentile(times,95))
