"""M2: train/fine-tune each baseline, save best validation checkpoint and reload."""
import argparse, gc, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import save_file, load_file
from src.data_pipeline import ROOT, PRE, DATA, EXP, config, dump, sha, verify_splits
from src.baselines.models import build, encode
from src.metrics import evaluate, scores, latency

SAVED=ROOT/'saved_models/baselines'
MANIFEST=ROOT/'saved_models/weights_manifest.json'

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def context():
    c=config(); verify_splits(); seed_all(c['seed'])
    vocab=json.loads((PRE/'vocab.json').read_text()); labels=json.loads((PRE/'class_map.json').read_text())
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return c,vocab,labels,device

def loader(split,c,vocab,tok,train=False):
    df=pd.read_csv(DATA/f'{split}.csv',keep_default_na=False)
    ids,mask=encode(df.text.tolist(),c,vocab,tok)
    ds=TensorDataset(ids,mask,torch.tensor(df.label.to_numpy(),dtype=torch.long))
    g=torch.Generator().manual_seed(c['seed'])
    return DataLoader(ds,batch_size=c['batch_size'] if train else c['eval_batch_size'],shuffle=train,generator=g,pin_memory=torch.cuda.is_available())

def signature():
    return {'config_sha256':sha(ROOT/'configs/config.yaml'),'split_sha256':sha(PRE/'split_hashes.json'),'vocab_sha256':sha(PRE/'vocab.json'),'class_map_sha256':sha(PRE/'class_map.json')}

def get_manifest():
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}

def train(name,force=False):
    c,vocab,labels,device=context(); SAVED.mkdir(parents=True,exist_ok=True)
    path=SAVED/f'{name}_best.safetensors'; artifacts=PRE/name
    manifest=get_manifest(); previous=manifest.get(name,{})
    if not force and path.exists() and previous.get('signature')==signature() and previous.get('sha256')==sha(path) and (EXP/f'{name}_history.csv').exists():
        print(f'{name}: verified existing best checkpoint; skipping training'); return
    model,tok=build(name,c,vocab,labels,artifacts,pretrained=True); model.to(device)
    tr=loader('train_used',c,vocab,tok,True); va=loader('val',c,vocab,tok)
    lr=c['transformer_lr'] if name in c['transformers'] else c['scratch_lr']
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=c['weight_decay'])
    use_amp=device.type=='cuda'; scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
    best=-1; stale=0; history=[]; best_epoch=0; begin=time.perf_counter()
    print(f'\n{name} on {device}, {len(tr.dataset)} train samples, LR={lr}',flush=True)
    for epoch in range(1,c['max_epochs']+1):
        model.train(); total=0.; correct=0; n=0
        for step,(ids,mask,y) in enumerate(tr,1):
            ids,mask,y=ids.to(device),mask.to(device),y.to(device); opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):
                logits=model(ids,mask); loss=torch.nn.functional.cross_entropy(logits,y)
            if not torch.isfinite(loss): raise RuntimeError(f'Nonfinite loss in {name}')
            scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); scaler.step(opt); scaler.update()
            total+=loss.item()*len(y); n+=len(y); correct+=(logits.argmax(-1)==y).sum().item()
            if step%100==0: print(f'  epoch {epoch}, batch {step}/{len(tr)}',flush=True)
        y,p,vl=evaluate(model,va,device); v=scores(y,p)
        row={'epoch':epoch,'train_loss':total/n,'train_accuracy':correct/n,'val_loss':vl,'val_accuracy':v['accuracy'],'val_macro_f1':v['macro_f1']}
        history.append(row); print(json.dumps(row),flush=True); pd.DataFrame(history).to_csv(EXP/f'{name}_history.csv',index=False)
        if v['macro_f1']>best+1e-6:
            best=v['macro_f1']; best_epoch=epoch; stale=0
            # Safe, portable checkpoint; only weights, no optimizer or executable pickle.
            tmp=path.with_suffix('.tmp'); save_file({k:t.detach().cpu().contiguous().clone() for k,t in model.state_dict().items()},str(tmp)); tmp.replace(path)
        else: stale+=1
        if stale>=c['patience']: print('Early stopping',flush=True); break
    manifest=get_manifest(); manifest[name]={'filename':path.relative_to(ROOT).as_posix(),'parameter_count':sum(p.numel() for p in model.parameters()),'trainable_parameter_count':sum(p.numel() for p in model.parameters() if p.requires_grad),'size_mb':path.stat().st_size/1e6,'framework':f'PyTorch {torch.__version__}','best_val_epoch':best_epoch,'best_val_macro_f1':best,'epochs_run':len(history),'training_seconds':round(time.perf_counter()-begin,2),'learning_rate':lr,'sha256':sha(path),'signature':signature(),'reloaded':False}
    dump(manifest,MANIFEST); del model,opt,tr,va; gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()
    print(f'Saved {path.name}, best epoch {best_epoch}',flush=True)

def reload_model(name):
    c,vocab,labels,device=context(); entry=get_manifest()[name]; path=ROOT/entry['filename']
    assert entry['signature']==signature(), 'Configuration/splits changed; train again with matching artifacts.'
    assert sha(path)==entry['sha256'], 'Checkpoint checksum mismatch'
    model,tok=build(name,c,vocab,labels,PRE/name,pretrained=False)
    model.load_state_dict(load_file(str(path),device='cpu'),strict=True); model.to(device).eval()
    return model,tok,c,vocab,labels,device

def benchmark(name):
    from sklearn.metrics import confusion_matrix, classification_report
    model,tok,c,vocab,labels,device=reload_model(name)
    te=loader('test',c,vocab,tok); y,p,loss=evaluate(model,te,device); pred=p.argmax(1)
    result=scores(y,p); mean,p95=latency(model,te,device,c['latency_samples']); manifest=get_manifest(); entry=manifest[name]
    result.update({'model':name,'test_loss':loss,'parameters_m':entry['parameter_count']/1e6,'latency_ms':mean,'latency_p95_ms':p95,'size_mb':entry['size_mb'],'best_val_epoch':entry['best_val_epoch'],'best_val_macro_f1':entry['best_val_macro_f1'],'test_samples':len(y),'device':torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU','latency_scope':'FP32 single sample model forward, excluding tokenization and transfer'})
    names=[k for k,_ in sorted(labels.items(),key=lambda kv:kv[1])]
    cm=confusion_matrix(y,pred,labels=list(range(len(names))))
    pd.DataFrame(cm,index=names,columns=names).to_csv(EXP/f'{name}_confusion.csv')
    pd.DataFrame(classification_report(y,pred,labels=list(range(len(names))),target_names=names,output_dict=True,zero_division=0)).T.to_csv(EXP/f'{name}_class_report.csv')
    df=pd.read_csv(DATA/'test.csv',keep_default_na=False); df['prediction']=[names[i] for i in pred]; df['confidence']=p.max(1); df.to_csv(EXP/f'{name}_predictions.csv',index=False)
    np.savez_compressed(EXP/f'{name}_probabilities.npz',y=y,probabilities=p)
    dump(result,EXP/f'{name}_metrics.json'); entry['reloaded']=True; dump(manifest,MANIFEST)
    print(json.dumps(result,indent=2)); del model,te; gc.collect()
    if device.type=='cuda': torch.cuda.empty_cache()
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--model',choices=['all','textcnn','bilstm','distilbert','roberta'],default='all'); parser.add_argument('--action',choices=['train','evaluate','both'],default='both'); parser.add_argument('--force',action='store_true'); args=parser.parse_args()
    for name in config()['models'] if args.model=='all' else [args.model]:
        if args.action in ('train','both'): train(name,args.force)
        if args.action in ('evaluate','both'): benchmark(name)
