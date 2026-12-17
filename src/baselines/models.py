"""Two scratch neural networks and two pretrained transformer classifiers."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
from src.data_pipeline import tokens

class TextCNN(nn.Module):
    def __init__(self, n_vocab, n_labels, emb=128, hidden=96):
        super().__init__(); self.embedding=nn.Embedding(n_vocab,emb,padding_idx=0)
        self.convs=nn.ModuleList([nn.Conv1d(emb,hidden,k,padding=k//2) for k in (3,5,7)])
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(hidden*3,n_labels))
    def forward(self,input_ids,attention_mask):
        x=self.embedding(input_ids).transpose(1,2)
        features=[torch.relu(conv(x)).masked_fill(~attention_mask[:,None,:].bool(),-1e4).amax(dim=-1) for conv in self.convs]
        return self.head(torch.cat(features,dim=1))

class BiLSTM(nn.Module):
    def __init__(self,n_vocab,n_labels,emb=128,hidden=96):
        super().__init__(); self.embedding=nn.Embedding(n_vocab,emb,padding_idx=0)
        self.rnn=nn.LSTM(emb,hidden,batch_first=True,bidirectional=True)
        self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(hidden*2,n_labels))
    def forward(self,input_ids,attention_mask):
        lengths=attention_mask.sum(1).clamp(min=1).cpu()
        packed=pack_padded_sequence(self.embedding(input_ids),lengths,batch_first=True,enforce_sorted=False)
        _,(h,_)=self.rnn(packed)
        return self.head(torch.cat([h[-2],h[-1]],dim=1))

class TransformerClassifier(nn.Module):
    def __init__(self,net): super().__init__(); self.net=net
    def forward(self,input_ids,attention_mask): return self.net(input_ids=input_ids,attention_mask=attention_mask).logits

def build(name,c,vocab,labels,artifact_dir,pretrained=True):
    if name in ('textcnn','bilstm'):
        cls=TextCNN if name=='textcnn' else BiLSTM
        return cls(len(vocab),len(labels),c['embedding_dim'],c['hidden_dim']),None
    if pretrained:
        model_id=c['transformers'][name]
        tok=AutoTokenizer.from_pretrained(model_id)
        net=AutoModelForSequenceClassification.from_pretrained(model_id,num_labels=len(labels),label2id=labels,id2label={v:k for k,v in labels.items()})
        artifact_dir.mkdir(parents=True,exist_ok=True); tok.save_pretrained(artifact_dir); net.config.save_pretrained(artifact_dir)
    else:
        tok=AutoTokenizer.from_pretrained(artifact_dir,local_files_only=True)
        net=AutoModelForSequenceClassification.from_config(AutoConfig.from_pretrained(artifact_dir,local_files_only=True))
    return TransformerClassifier(net),tok

def encode(texts,c,vocab,tok=None):
    if tok is not None:
        out=tok(list(texts),padding='max_length',truncation=True,max_length=c['max_length'],return_tensors='pt')
        return out['input_ids'],out['attention_mask']
    rows=[]
    for text in texts:
        ids=[vocab.get(t,1) for t in tokens(text)][:c['max_length']] or [1]
        rows.append(ids+[0]*(c['max_length']-len(ids)))
    ids=torch.tensor(rows,dtype=torch.long); return ids,(ids!=0).long()
