import sys, tempfile, json, hashlib
from pathlib import Path
import torch
from safetensors.torch import save_file
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.proposed_model import make_model, encode, VARIANTS
from src.inference import ModelPredictor
from torch.nn.functional import cross_entropy

torch.manual_seed(42); torch.set_num_threads(1)
vocab={'<PAD>':0,'<UNK>':1,'is':2,'burger':3,'available':4,'today':5,'what':6,'price':7}
meta=dict(n_vocab=len(vocab),n_labels=32,embedding_dim=100,hidden_dim=96,filters=64,max_length=48,vocab_file='vocab.json')
x,m=encode(['is burger available today','what price'],vocab,48); y=torch.tensor([0,1])
print('LAB 4 | Local implementation smoke test (CPU)')
print('Toy inputs and random initialization; not benchmark results.')
for name, flags in VARIANTS.items():
    model=make_model(meta,name); out,att=model(x,m,return_attention=True)
    ce=cross_entropy(out,y,reduction='none'); loss=(((1-torch.exp(-ce))**2)*ce).mean() if flags['focal'] else ce.mean();loss.backward()
    assert out.shape==(2,32) and torch.isfinite(loss) and torch.allclose(att.sum(1),torch.ones(2),atol=1e-5)
    assert any(p.grad is not None for p in model.parameters())
    assert (model.embedding.weight.grad is None)==flags['glove'], 'GloVe variants must keep the embedding frozen'
    print(f'{name:19s} logits={tuple(out.shape)}  backward=PASS  mask=PASS  frozen_embedding={flags["glove"]}')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp); pre=root/'saved_models/preprocessors'; pre.mkdir(parents=True); prop=root/'saved_models/proposed';prop.mkdir(parents=True)
    v=pre/'vocab.json'; v.write_text(json.dumps(vocab)); c=pre/'class_map.json';c.write_text(json.dumps({f'test_label_{i}':i for i in range(32)})); p=prop/'best_model.safetensors'; model=make_model(meta);save_file(model.state_dict(),str(p)); sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    (pre/'lab4_model.json').write_text(json.dumps(dict(meta,variant='full',checkpoint_sha256=sha(p),vocab_sha256=sha(v),class_map_sha256=sha(c))))
    pred=ModelPredictor(root=root,device='cpu'); result=pred.predict('is burger available today'); assert set(result)=={'prediction','confidence','latency_ms','explanation'} and len(result['explanation']['tokens'])==4
    assert not (root/'data').exists()
    print('\nStandalone inference fixture (untrained weights)')
    print('Checkpoint reload and checksums: PASS')
    print('No dataset directory: PASS')
    print('Returned fields:', ', '.join(result.keys()))
    print('Token attributions:',len(result['explanation']['tokens']))
    print('Output contract: PASS (no accuracy claim)')
