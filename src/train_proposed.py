"""Train the proposed HybridNet and its ablation variants on the locked Lab 3 dataset."""
import argparse, gc, json, random, shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import save_file, load_file
from sklearn.metrics import confusion_matrix
from src.data_pipeline import ROOT, PRE, DATA, EXP, config, dump, sha, verify_splits
from src.metrics import evaluate, scores, latency
from src.proposed_model import VARIANTS, encode, make_model
from src import glove_vocab

OUT = EXP / 'lab4'
MANIFEST = ROOT / 'saved_models/weights_manifest.json'
PROPOSED = ROOT / 'saved_models/proposed'
ABL = ROOT / 'saved_models/ablations'


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def context():
    verify_splits()
    c = config()
    settings = json.loads((ROOT / 'configs/lab4.json').read_text())
    labels = json.loads((PRE / 'class_map.json').read_text())
    assert len(labels) == 32, 'Expected original 32 classes'
    counts = {s: len(pd.read_csv(DATA / f'{s}.csv')) for s in ('train', 'val', 'test', 'train_used')}
    assert counts == dict(train=20686, val=4427, test=4427, train_used=6400), f'Not the original Lab 3 dataset: {counts}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return c, settings, labels, device


def variant_setup(variant, c, labels):
    """Vocabulary file, model metadata and optional pretrained embedding table for one variant."""
    base = dict(n_labels=len(labels), hidden_dim=c['hidden_dim'], filters=64, max_length=c['max_length'])
    if VARIANTS[variant]['glove']:
        info = glove_vocab.build()
        vocab = json.loads(glove_vocab.VOCAB.read_text())
        init = load_file(str(glove_vocab.INIT))['embedding']
        meta = dict(base, n_vocab=len(vocab), embedding_dim=info['dim'], vocab_file=glove_vocab.VOCAB.name)
        return vocab, meta, init
    vocab = json.loads((PRE / 'vocab.json').read_text())  # Lab 3 training-only vocabulary
    meta = dict(base, n_vocab=len(vocab), embedding_dim=c['embedding_dim'], vocab_file='vocab.json')
    return vocab, meta, None


def loader(split, c, vocab, shuffle=False):
    df = pd.read_csv(DATA / f'{split}.csv', keep_default_na=False)
    ids, mask = encode(df.text.tolist(), vocab, c['max_length'])
    y = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    return DataLoader(TensorDataset(ids, mask, y), batch_size=c['batch_size'] if shuffle else c['eval_batch_size'],
                      shuffle=shuffle, generator=torch.Generator().manual_seed(c['seed']), pin_memory=torch.cuda.is_available())


def objective(logits, y, focal, gamma):
    ce = torch.nn.functional.cross_entropy(logits.float(), y, reduction='none')
    return (((1 - torch.exp(-ce)) ** gamma) * ce).mean() if focal else ce.mean()


def sig(variant):
    files = ['configs/config.yaml', 'configs/lab4.json', 'src/proposed_model.py', 'src/train_proposed.py',
             'saved_models/preprocessors/split_hashes.json', 'saved_models/preprocessors/vocab.json',
             'saved_models/preprocessors/class_map.json']
    if VARIANTS[variant]['glove']:
        files += ['saved_models/preprocessors/lab4_vocab.json', 'saved_models/preprocessors/lab4_glove_init.safetensors']
    return {k: sha(ROOT / k) for k in files}


def manifest():
    return json.loads(MANIFEST.read_text())


def save_metrics(name, model, te, device, entry, labels):
    y, p, loss = evaluate(model, te, device)
    pred = p.argmax(1)
    res = scores(y, p)
    mean, p95 = latency(model, te, device, config()['latency_samples'])
    res.update(model=name, test_loss=loss, parameters_m=entry['parameter_count'] / 1e6,
               trainable_parameters_m=entry.get('trainable_parameter_count', entry['parameter_count']) / 1e6,
               latency_ms=mean, latency_p95_ms=p95, size_mb=entry['size_mb'], best_val_epoch=entry['best_val_epoch'],
               best_val_macro_f1=entry['best_val_macro_f1'], test_samples=len(y),
               device=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU')
    names = [k for k, _ in sorted(labels.items(), key=lambda x: x[1])]
    cm = confusion_matrix(y, pred, labels=list(range(len(names))))
    pd.DataFrame(cm, index=names, columns=names).to_csv(OUT / f'{name}_confusion.csv')
    np.savez_compressed(OUT / f'{name}_probabilities.npz', y=y, probabilities=p)
    df = pd.read_csv(DATA / 'test.csv', keep_default_na=False)
    df['prediction'] = [names[i] for i in pred]
    df['confidence'] = p.max(1)
    df.to_csv(OUT / f'{name}_predictions.csv', index=False)
    dump(res, OUT / f'{name}_metrics.json')
    return res


def train(variant):
    c, s, labels, device = context()
    seed_all(c['seed'])
    for d in (OUT, ABL, PROPOSED):
        d.mkdir(parents=True, exist_ok=True)
    vocab, meta, init = variant_setup(variant, c, labels)
    path = ABL / f'{variant}.safetensors'
    key = 'lab4_' + variant
    old = manifest().get(key, {})
    if path.exists() and old.get('signature') == sig(variant) and old.get('sha256') == sha(path) and (OUT / f'{variant}_history.csv').exists():
        print('Verified existing checkpoint:', variant, flush=True)
    else:
        seed_all(c['seed'])
        model = make_model(meta, variant)
        if init is not None:
            model.embedding.weight.data.copy_(init)  # pretrained GloVe vectors, kept frozen
        model.to(device)
        tr = loader('train_used', c, vocab, True)
        va = loader('val', c, vocab)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=s['learning_rate'], weight_decay=c['weight_decay'])
        best, stale, best_epoch, history = -1, 0, 0, []
        print(f'\n{variant} on {device}: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable / '
              f'{sum(p.numel() for p in model.parameters()):,} total parameters, vocab {len(vocab):,}', flush=True)
        for epoch in range(1, s['max_epochs'] + 1):
            model.train(); total = 0.; correct = 0; n = 0
            for ids, mask, y in tr:
                ids, mask, y = ids.to(device), mask.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(ids, mask)
                loss = objective(logits, y, VARIANTS[variant]['focal'], s['gamma'])
                assert torch.isfinite(loss)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                total += loss.item() * len(y); correct += (logits.argmax(1) == y).sum().item(); n += len(y)
            yy, pp, vl = evaluate(model, va, device)
            sc = scores(yy, pp)
            row = dict(epoch=epoch, train_objective_loss=total / n, train_accuracy=correct / n, val_cross_entropy=vl,
                       val_accuracy=sc['accuracy'], val_macro_f1=sc['macro_f1'])
            history.append(row)
            pd.DataFrame(history).to_csv(OUT / f'{variant}_history.csv', index=False)
            print(variant, json.dumps(row), flush=True)
            if sc['macro_f1'] > best + 1e-6:
                best, best_epoch, stale = sc['macro_f1'], epoch, 0
                save_file({k: t.detach().cpu().contiguous().clone() for k, t in model.state_dict().items()}, str(path))
            else:
                stale += 1
            if stale >= s['patience']:
                print('Early stopping', flush=True)
                break
        entry = dict(filename=path.relative_to(ROOT).as_posix(),
                     parameter_count=sum(p.numel() for p in model.parameters()),
                     trainable_parameter_count=sum(p.numel() for p in model.parameters() if p.requires_grad),
                     size_mb=path.stat().st_size / 1e6, best_val_epoch=best_epoch, best_val_macro_f1=best,
                     epochs_run=len(history), framework=f'PyTorch {torch.__version__}', sha256=sha(path),
                     signature=sig(variant), variant=VARIANTS[variant], vocab_file=meta['vocab_file'], reloaded=False)
        entries = manifest(); entries[key] = entry; dump(entries, MANIFEST)
        del model, opt, tr, va; gc.collect()

    # Reload the saved checkpoint in a fresh model and evaluate it on the locked test set.
    entry = manifest()[key]
    assert sha(path) == entry['sha256']
    model = make_model(meta, variant)
    model.load_state_dict(load_file(str(path)), strict=True)
    model.to(device).eval()
    te = loader('test', c, vocab)
    res = save_metrics(variant, model, te, device, entry, labels)
    entry['reloaded'] = True
    entries = manifest(); entries[key] = entry
    if variant == 'full':
        dest = PROPOSED / 'best_model.safetensors'
        shutil.copyfile(path, dest)
        vocab_path = PRE / meta['vocab_file']
        deployment = dict(meta, variant='full', checkpoint_sha256=sha(dest), vocab_sha256=sha(vocab_path),
                          class_map_sha256=sha(PRE / 'class_map.json'))
        dump(deployment, PRE / 'lab4_model.json')
        entries['proposed'] = dict(entry, filename=dest.relative_to(ROOT).as_posix(), sha256=sha(dest))
    dump(entries, MANIFEST)
    print(json.dumps(res, indent=2), flush=True)
    del model, te; gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=list(VARIANTS), default='full')
    train(p.parse_args().variant)
