"""M1: download source, build fixed stratified splits, fit vocabulary on train only."""
import hashlib, json, re, unicodedata
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import yaml
from sklearn.model_selection import train_test_split
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / 'saved_models/preprocessors'
EXP = ROOT / 'experiments'
DATA = ROOT / 'data'

def config():
    return yaml.safe_load((ROOT/'configs/config.yaml').read_text())

def dump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def normalize(s):
    s = unicodedata.normalize('NFKC', str(s)).lower()
    s = re.sub(r'\{\{\s*([\w -]+)\s*\}\}', r' \1 ', s)
    return ' '.join(re.findall(r"[\w]+(?:'[\w]+)?", s))

def tokens(s):
    return normalize(s).split()

# Explicitly synthetic extensions, separated by template family before splitting.
ITEMS = ['zinger burger','chicken pizza','beef burger','cheese fries','chicken wrap','pasta','fish sandwich','garlic bread','chocolate cake','mango shake','grilled chicken','club sandwich','veggie pizza','fried rice','lemonade','ice cream','chicken wings','brownie','samosa','milkshake']
TEMPLATES = {
 'check_item_availability': {
 'train':['is {item} in stock right now','can I get {item} today','do you still have {item} available','has {item} sold out','is there any {item} left','are you serving {item} at the moment','could I order {item} now','please confirm availability of {item}','do you have stock of {item}','can the kitchen prepare {item} now'],
 'val':['is {item} currently on hand','tell me whether {item} is sold out'],
 'test':['would I be able to buy {item} this minute','before ordering I need to know if {item} is still being served']},
 'check_item_price': {
 'train':['how much is {item}','what is the price of {item}','tell me the cost of {item}','how many rupees does {item} cost','what do you charge for {item}','can you quote the price for {item}','please check the current rate of {item}','how expensive is {item}','what would I pay for {item}','give me the listed price of {item}'],
 'val':['what is the amount payable for {item}','could you share the latest cost of {item}'],
 'test':['if I purchase {item} what will it set me back','I want to know the selling rate for {item} before placing my order']}}

def prepare():
    c = config(); seed = c['seed']
    for p in [PRE, EXP, DATA]: p.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(repo_id=c['dataset_id'], filename=c['dataset_file'], repo_type='dataset')
    raw = pd.read_csv(path)
    assert {'instruction','intent'}.issubset(raw.columns), raw.columns
    base = raw[['instruction','intent']].dropna().copy()
    base['row_id'] = ['bitext:'+str(i) for i in base.index]
    base['text'] = base.instruction.astype(str).str.strip()
    base['intent'] = base.intent.astype(str).str.strip()
    base['key'] = base.text.map(normalize)
    base = base[(base.key!='') & (base.intent!='')]
    conflict = base.groupby('key').intent.nunique(); bad = set(conflict[conflict>1].index)
    base = base[~base.key.isin(bad)].drop_duplicates('key').copy()
    base['source']='bitext'; base['family']=''
    cols=['row_id','text','intent','key','source','family']
    base=base[cols]
    a,b,d=c['split_ratios']; assert abs(a+b+d-1)<1e-8
    tr, other = train_test_split(base, test_size=b+d, stratify=base.intent, random_state=seed)
    va, te = train_test_split(other, test_size=d/(b+d), stratify=other.intent, random_state=seed)
    frames={'train':tr.copy(),'val':va.copy(),'test':te.copy()}
    for label, groups in TEMPLATES.items():
        assert label not in set(base.intent)
        for split, templates in groups.items():
            rows=[]
            for j, t in enumerate(templates):
                for k, item in enumerate(ITEMS):
                    text=t.format(item=item)
                    rows.append(dict(row_id=f'custom:{label}:{split}:{j}:{k}',text=text,intent=label,key=normalize(text),source='custom_synthetic',family=f'{label}:{split}:{j}'))
            extra=pd.DataFrame(rows)
            extra=extra[~extra.key.isin(set(base.key))]
            frames[split]=pd.concat([frames[split],extra],ignore_index=True)
    # Drop any custom text already present in public data; avoid cross-split identical normalized text.
    seen=set()
    for s in ['train','val','test']:
        f=frames[s].drop_duplicates('key'); f=f[~f.key.isin(seen)].copy(); seen.update(f.key)
        frames[s]=f.sort_values('row_id').reset_index(drop=True)
    labels=sorted(frames['train'].intent.unique()); mapping={v:i for i,v in enumerate(labels)}
    for s,f in frames.items():
        assert set(f.intent)==set(labels), f'Missing class in {s}'
        f['label']=f.intent.map(mapping); f.to_csv(DATA/f'{s}.csv',index=False)
    for a,b in [('train','val'),('train','test'),('val','test')]:
        assert not set(frames[a].key)&set(frames[b].key)
        assert not set(frames[a].row_id)&set(frames[b].row_id)
        assert not (set(frames[a].family)-{''})&(set(frames[b].family)-{''})
    train=frames['train']
    if c['mode']=='fast':
        train=pd.concat([g.sample(min(len(g),c['fast_train_per_class']),random_state=seed) for _,g in train.groupby('intent')]).sort_values('row_id').reset_index(drop=True)
    elif c['mode']!='full': raise ValueError('mode must be fast or full')
    train.to_csv(DATA/'train_used.csv',index=False)
    counts=Counter(t for s in train.text for t in tokens(s))
    vocab={'<PAD>':0,'<UNK>':1}
    for t,_ in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0]))[:c['vocab_size']-2]: vocab[t]=len(vocab)
    dump(vocab, PRE/'vocab.json'); dump(mapping, PRE/'class_map.json')
    dump({'max_length':c['max_length'],'normalization':'NFKC lowercase word tokens; placeholders converted to words','fit_on':'train_used.csv','mode':c['mode']},PRE/'preprocessing.json')
    dump({s:f.row_id.tolist() for s,f in frames.items()}|{'train_used':train.row_id.tolist()},PRE/'split_indices.json')
    # Record locked hashes for Lab 4, so no silent change in test examples is possible.
    hashes={s:sha(DATA/f'{s}.csv') for s in ['train','val','test','train_used']}
    dump(hashes, PRE/'split_hashes.json')
    split_table=pd.DataFrame({s:f.intent.value_counts() for s,f in frames.items()}).fillna(0).astype(int)
    split_table['train_used']=train.intent.value_counts(); split_table.to_csv(EXP/'class_distribution.csv')
    report={'source':c['dataset_id'],'source_sha256':sha(path),'license':'CDLA-Sharing-1.0','raw_rows':len(raw),'public_rows_after_cleaning':len(base),'conflicting_normalized_keys_removed':len(bad),'num_classes':len(labels),'split_counts':{s:len(f) for s,f in frames.items()}|{'train_used':len(train)},'source_counts':{s:f.source.value_counts().to_dict() for s,f in frames.items()},'mode':c['mode'],'seed':seed,'exact_normalized_overlap':0,'custom_template_family_overlap':0,'limitation':'Public synthetic paraphrases may share underlying templates; exact normalized overlap is checked but semantic near-duplicate leakage is not ruled out.'}
    dump(report, EXP/'dataset_verification.json'); print(json.dumps(report,indent=2)); return report

def verify_splits():
    for s,h in json.loads((PRE/'split_hashes.json').read_text()).items():
        assert sha(DATA/f'{s}.csv')==h, f'Locked split modified: {s}'

if __name__=='__main__': prepare()
