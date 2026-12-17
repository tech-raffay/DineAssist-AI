"""Create evidence for Lab 3 report; no invented measurements."""
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from src.data_pipeline import ROOT, PRE, EXP, config, dump, verify_splits
from src.baselines.train_baselines import get_manifest

def main():
    verify_splits(); names=config()['models']; entries=get_manifest()
    assert all(entries.get(n,{}).get('reloaded') for n in names), 'Run all four training and evaluation cells first.'
    df=pd.DataFrame([json.loads((EXP/f'{n}_metrics.json').read_text()) for n in names]); df.to_csv(EXP/'lab3_baselines_table.csv',index=False)
    figs=EXP/'plots'; figs.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout(); fig.savefig(figs/name,dpi=180,bbox_inches='tight'); plt.close(fig)
    dist=pd.read_csv(EXP/'class_distribution.csv',index_col=0)
    ax=dist[['train_used','val','test']].plot.bar(figsize=(14,5)); ax.set_ylabel('Samples'); ax.set_title('Locked dataset distribution by intent'); save(ax.figure,'dataset_distribution.png')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for n,ax in zip(names,axes.flat):
        h=pd.read_csv(EXP/f'{n}_history.csv'); ax.plot(h.epoch,h.train_loss,'o-',label='Train loss'); ax.plot(h.epoch,h.val_loss,'o-',label='Validation loss'); ax.set(title=n,xlabel='Epoch',ylabel='Cross-entropy'); ax.legend()
    save(fig,'learning_curves_loss.png')
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for n,ax in zip(names,axes.flat):
        h=pd.read_csv(EXP/f'{n}_history.csv'); ax.plot(h.epoch,h.train_accuracy,'o-',label='Train accuracy'); ax.plot(h.epoch,h.val_accuracy,'o-',label='Validation accuracy'); ax.plot(h.epoch,h.val_macro_f1,'o--',label='Validation macro F1'); ax.set(title=n,xlabel='Epoch',ylim=(0,1.02)); ax.legend()
    save(fig,'learning_curves_accuracy.png')
    for n in names:
        cm=pd.read_csv(EXP/f'{n}_confusion.csv',index_col=0); fig,ax=plt.subplots(figsize=(13,11)); normalized=cm.to_numpy()/np.maximum(cm.to_numpy().sum(1,keepdims=True),1); im=ax.imshow(normalized,vmin=0,vmax=1,cmap='Blues'); ax.set_xticks(range(len(cm)),cm.columns,rotation=90,fontsize=7); ax.set_yticks(range(len(cm)),cm.index,fontsize=7); ax.set(title=f'{n}: normalized confusion matrix',xlabel='Predicted',ylabel='True'); fig.colorbar(im,ax=ax); save(fig,f'{n}_confusion.png')
    fig,ax=plt.subplots(figsize=(8,4)); df.set_index('model')[['accuracy','macro_precision','macro_recall','macro_f1','roc_auc_macro_ovr','pr_auc_macro_ap']].plot.bar(ax=ax); ax.set_ylim(0,1.05); ax.legend(fontsize=7,ncol=2); ax.set_ylabel('Score'); save(fig,'model_comparison.png')
    fig,ax=plt.subplots(figsize=(7,4)); df.set_index('model')['latency_ms'].plot.bar(ax=ax); ax.set_ylabel('ms / sample'); save(fig,'latency.png')
    fig,ax=plt.subplots(figsize=(7,4)); df.set_index('model')['parameters_m'].plot.bar(ax=ax); ax.set_ylabel('Parameters (millions)'); save(fig,'parameters.png')
    for curve in ('roc','pr'):
        fig,ax=plt.subplots(figsize=(6,5))
        for n in names:
            a=np.load(EXP/f'{n}_probabilities.npz'); p=a['probabilities']; hot=np.eye(p.shape[1])[a['y']].ravel(); prob=p.ravel()
            if curve=='roc':
                x,y,_=roc_curve(hot,prob); label=f'{n} ({auc(x,y):.3f})'; ax.set(xlabel='False positive rate',ylabel='True positive rate')
            else:
                y,x,_=precision_recall_curve(hot,prob); label=f'{n} ({average_precision_score(hot,prob):.3f})'; ax.set(xlabel='Recall',ylabel='Precision')
            ax.plot(x,y,label=label)
        ax.set_title(f'Micro-averaged {curve.upper()} curves (table uses macro metrics)'); ax.legend(fontsize=8); save(fig,f'{curve}_curves.png')
    best=df.loc[df.best_val_macro_f1.idxmax()]; fastest=df.loc[df.latency_ms.idxmin()]; lines=['# Empirical gap analysis — Lab 3','',f"Validation-selected baseline: **{best.model}** (validation macro F1 {best.best_val_macro_f1:.4f}; held-out test macro F1 {best.macro_f1:.4f}).",f"Fastest measured model: **{fastest.model}**, {fastest.latency_ms:.2f} ms/sample on {fastest.device}.",'','## Observed weaknesses']
    for n in names:
        cm=pd.read_csv(EXP/f'{n}_confusion.csv',index_col=0); norm=cm.to_numpy()/np.maximum(cm.to_numpy().sum(1,keepdims=True),1); r=np.diag(norm); worst=int(r.argmin()); arr=norm.copy(); np.fill_diagonal(arr,0); i,j=np.unravel_index(arr.argmax(),arr.shape)
        h=pd.read_csv(EXP/f'{n}_history.csv'); m=h.loc[h.val_macro_f1.idxmax()]; row=df[df.model==n].iloc[0]; lines.append(f"- {n}: weakest recall {cm.index[worst]} ({r[worst]:.3f}); largest off-diagonal normalized confusion {cm.index[i]} → {cm.columns[j]} ({arr[i,j]:.3f}); best-epoch train–validation accuracy gap {m.train_accuracy-m.val_accuracy:+.3f}; latency {row.latency_ms:.2f} ms.")
    lines+=['','## Lab 4 hypotheses','Investigate a compact CNN–BiLSTM–attention classifier for a better latency/accuracy trade-off. Test component ablations on the locked splits; do not tune on held-out test outcomes. A poor class recall may motivate training-only balancing or harder examples. These are hypotheses, not demonstrated improvements.','','## Limitations','Bitext and custom additions are synthetic; public paraphrases may overlap semantically across splits. The custom template families are held apart. Real customer queries and production API integration remain unvalidated. Macro PR-AUC is average precision (AP); latency excludes tokenization and transfer.']
    (EXP/'gap_analysis.md').write_text('\n'.join(lines),encoding='utf-8'); print(df.to_string(index=False)); print('\n'+'\n'.join(lines))

if __name__=='__main__': main()
