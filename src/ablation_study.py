"""Single-factor ablation, matched baseline re-evaluation and report evidence."""
import argparse,gc,json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve,auc,precision_recall_curve,average_precision_score
from src.data_pipeline import ROOT,PRE,EXP,config,verify_splits,dump
from src.baselines.train_baselines import reload_model,loader as baseline_loader,get_manifest
from src.train_proposed import OUT,save_metrics,train,context
from src.proposed_model import VARIANTS,tokenize
from src.inference import ModelPredictor

BASE=['textcnn','bilstm','distilbert','roberta']; MAIN=BASE+['full']; ALL=MAIN+['without_attention','without_cnn','without_focal']
def readmetric(n):return json.loads((OUT/f'{n}_metrics.json').read_text())
def rebenchmark():
    OUT.mkdir(parents=True,exist_ok=True);verify_splits()
    for n in BASE:
        model,tok,c,vocab,labels,device=reload_model(n);te=baseline_loader('test',c,vocab,tok);save_metrics(n,model,te,device,get_manifest()[n],labels);print('Re-evaluated',n,flush=True);del model,te;gc.collect()
        if device.type=='cuda':torch.cuda.empty_cache()

CUSTOM=['check_item_availability','check_item_price']
def custom_intent_recall():
    """Recall on the two project-specific intents that the Lab 3 gap analysis identified as the main weakness."""
    rows=[]
    for n in MAIN+[k for k in VARIANTS if k!='full']:
        df=pd.read_csv(OUT/f'{n}_predictions.csv',keep_default_na=False);row=dict(model=n)
        for c in CUSTOM:
            s=df[df.intent==c];row[f'{c}_recall']=float((s.prediction==c).mean());row[f'{c}_support']=len(s)
        rows.append(row)
    t=pd.DataFrame(rows);t.to_csv(EXP/'lab4_custom_intent_recall.csv',index=False);print(t.to_string(index=False))

def plot_all():
    verify_splits();pdir=OUT/'plots';pdir.mkdir(parents=True,exist_ok=True)
    def save(fig,name):fig.tight_layout();fig.savefig(pdir/name,dpi=240,bbox_inches='tight');plt.close(fig)
    master=pd.DataFrame([readmetric(n) for n in MAIN]);master['category']=['Baseline']*4+['Proposed'];master['research_ref']=['Gupta et al. (2024); Muhammad et al. (2024)','Jbene et al. (2025); Muhammad et al. (2024)','Jbene et al. (2025); Sofia et al. (2025)','Jbene et al. (2025); Wang et al. (2024)','DineAssist HybridNet (ours)'];master['model']=master.model.replace({'full':'DineAssist HybridNet'});master.to_csv(EXP/'lab4_master_comparison.csv',index=False)
    ab=pd.DataFrame([readmetric(n) for n in VARIANTS]);full=ab.iloc[0];ab['delta_macro_f1_pp']=(ab.macro_f1-full.macro_f1)*100;ab['delta_accuracy_pp']=(ab.accuracy-full.accuracy)*100;ab['delta_latency_ms']=ab.latency_ms-full.latency_ms;ab['cnn']=ab.model.map(lambda n:VARIANTS[n]['cnn']);ab['attention']=ab.model.map(lambda n:VARIANTS[n]['attention']);ab['focal']=ab.model.map(lambda n:VARIANTS[n]['focal']);ab['glove']=ab.model.map(lambda n:VARIANTS[n]['glove']);ab.to_csv(EXP/'lab4_ablation_table.csv',index=False)
    custom_intent_recall()
    print(master.to_string(index=False));print(ab.to_string(index=False))
    fig,ax=plt.subplots(figsize=(8,4));ax.bar(ab.model,ab.delta_macro_f1_pp);ax.axhline(0,color='black',lw=.8);ax.set(ylabel='Macro-F1 difference (percentage points)',title='Ablation: variant minus full model');ax.tick_params(axis='x',rotation=15);save(fig,'ablation_delta.png')
    fig,ax=plt.subplots(figsize=(7,5));ax.scatter(master.latency_ms,master.macro_f1*100);[ax.annotate(r.model,(r.latency_ms,r.macro_f1*100),xytext=(4,5),textcoords='offset points',fontsize=8) for r in master.itertuples()];ax.set(xlabel='Forward latency (ms/sample)',ylabel='Macro-F1 (%)',title='Accuracy–latency trade-off');save(fig,'tradeoff.png')
    for n in MAIN:
        cm=pd.read_csv(OUT/f'{n}_confusion.csv',index_col=0);a=cm.to_numpy();norm=a/np.maximum(a.sum(1,keepdims=True),1);fig,ax=plt.subplots(figsize=(13,11));im=ax.imshow(norm,vmin=0,vmax=1,cmap='Blues');ax.set_xticks(range(len(cm)),cm.columns,rotation=90,fontsize=8);ax.set_yticks(range(len(cm)),cm.index,fontsize=8);ax.set(title=f'{n}: normalized confusion matrix',xlabel='Predicted intent',ylabel='True intent');fig.colorbar(im,ax=ax);save(fig,f'{n}_confusion.png')
    for kind in ['roc','pr']:
        fig,ax=plt.subplots(figsize=(7,5))
        for n in MAIN:
            z=np.load(OUT/f'{n}_probabilities.npz');p=z['probabilities'];h=np.eye(p.shape[1])[z['y']].ravel();q=p.ravel()
            if kind=='roc':x,y,_=roc_curve(h,q);label=f'{n} ({auc(x,y):.4f})';ax.set(xlabel='False-positive rate',ylabel='True-positive rate')
            else:y,x,_=precision_recall_curve(h,q);label=f'{n} ({average_precision_score(h,q):.4f})';ax.set(xlabel='Recall',ylabel='Precision')
            ax.plot(x,y,label=label)
        ax.set_title(f'Micro-averaged {kind.upper()} (table uses macro metrics)');ax.legend(fontsize=8);save(fig,f'{kind}_curves.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4));
    for n in VARIANTS:
        h=pd.read_csv(OUT/f'{n}_history.csv');axes[0].plot(h.epoch,h.val_cross_entropy,'o-',label=n);axes[1].plot(h.epoch,h.val_macro_f1,'o-',label=n)
    axes[0].set(title='Validation cross-entropy',xlabel='Epoch');axes[1].set(title='Validation macro-F1',xlabel='Epoch');axes[1].legend(fontsize=7);save(fig,'validation_curves.png')
    v3=json.loads((PRE/'vocab.json').read_text());v4=json.loads((PRE/'lab4_vocab.json').read_text());cases=[];seen=set();predictor=ModelPredictor()
    # Prefer five distinct proposed-model errors; supplement with other measured errors only if fewer exist.
    for n in ['full']+BASE:
        df=pd.read_csv(OUT/f'{n}_predictions.csv',keep_default_na=False);bad=df[df.intent!=df.prediction].sort_values(['confidence','row_id'],ascending=[False,True]);
        for _,r in bad.iterrows():
            if r.row_id in seen:continue
            ts=tokenize(r.text);v=v4 if n=='full' else v3;unknown=[t for t in ts if t not in v];overlap=sorted(set(ts)&set(str(r.prediction).split('_')));why=(f'Unseen tokens in training vocabulary: {", ".join(unknown[:8])}; possible lexical coverage issue.' if unknown and n in ['full','textcnn','bilstm'] else f'Potential intent ambiguity between {r.intent} and {r.prediction}; inspect the full wording against both label definitions.')
            a=predictor.predict(r.text)['explanation']['tokens'] if n=='full' else [];top=sorted(a,key=lambda x:x['probability_drop'],reverse=True)[:3]
            cases.append(dict(model=n,row_id=r.row_id,query=r.text,true_intent=r.intent,predicted_intent=r.prediction,confidence=r.confidence,root_cause_hypothesis=why,top_occlusion_tokens=', '.join(f"{t['token']} ({t['probability_drop']:+.3f})" for t in top)));seen.add(r.row_id)
            if len(cases)>=5:break
        if len(cases)>=5:break
    pd.DataFrame(cases).to_csv(EXP/'lab4_failure_cases.csv',index=False)
    queries=['Could you tell me if the garlic bread is still available this evening?','What would the chicken wrap cost me today?','Can you check where my delivery has reached?'];out=[]
    for i,q in enumerate(queries):
        result=predictor.predict(q);out.append(dict(query=q,**result));ts=result['explanation']['tokens'];fig,ax=plt.subplots(figsize=(8,3.2));ax.barh(range(len(ts)),[t['probability_drop'] for t in ts]);ax.set_yticks(range(len(ts)),[t['token'] for t in ts]);ax.invert_yaxis();ax.axvline(0,color='black',lw=.7);ax.set(title=result['prediction'],xlabel='Predicted-class probability change after UNK replacement');save(fig,f'xai_{i+1}.png')
    dump(out,OUT/'inference_examples.json')
    print(pd.DataFrame(cases).to_string(index=False));print(json.dumps(out,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['baselines','train','report','all'],default='all');a=p.parse_args().action
    if a in ['baselines','all']:rebenchmark()
    if a in ['train','all']:
        for n in VARIANTS:train(n)
    if a in ['report','all']:plot_all()
