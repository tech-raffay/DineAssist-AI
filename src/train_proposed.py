"""Train the proposed HybridNet and its ablation variants on the locked Lab 3 dataset.

The active experiment (v1 'lab4' or v2 'lab4v2') comes from src/lab4_config.py.
"""
import argparse, gc, json, random, shutil
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from safetensors.torch import save_file, load_file
from sklearn.metrics import confusion_matrix
from src.data_pipeline import ROOT, PRE, DATA, EXP, config, dump, sha, verify_splits
from src.metrics import evaluate, scores, latency
from src.proposed_model import encode, make_model
from src import glove_vocab, lab4_config, augment

MANIFEST = ROOT / 'saved_models/weights_manifest.json'


def P():
    return lab4_config.paths()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def context():
    verify_splits()
    c = config()
    settings = lab4_config.settings()
    labels = json.loads((PRE / 'class_map.json').read_text(encoding='utf-8'))
    assert len(labels) == 32, 'Expected original 32 classes'
    counts = {s: len(pd.read_csv(DATA / f'{s}.csv')) for s in ('train', 'val', 'test', 'train_used')}
    assert counts == dict(train=20686, val=4427, test=4427, train_used=6400), f'Not the original Lab 3 dataset: {counts}'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return c, settings, labels, device


def variant_setup(variant, c, labels):
    """Vocabulary, model metadata, optional pretrained table and GloVe-row mask for one variant."""
    flags = lab4_config.variants()[variant]
    base = dict(n_labels=len(labels), hidden_dim=c['hidden_dim'], filters=64, max_length=c['max_length'], flags=flags)
    if flags['glove']:
        info = glove_vocab.build()
        vocab = json.loads(P()['vocab'].read_text(encoding='utf-8'))
        tensors = load_file(str(P()['init']))
        meta = dict(base, n_vocab=len(vocab), embedding_dim=info['dim'], vocab_file=P()['vocab'].name)
        return vocab, meta, tensors['embedding'], tensors.get('glove_mask')
    vocab = json.loads((PRE / 'vocab.json').read_text(encoding='utf-8'))  # Lab 3 training-only vocabulary
    meta = dict(base, n_vocab=len(vocab), embedding_dim=c['embedding_dim'], vocab_file='vocab.json')
    return vocab, meta, None, None


def training_frame(flags, labels, c):
    df = pd.read_csv(DATA / 'train_used.csv', keep_default_na=False)
    if flags.get('augment'):
        df = pd.concat([df, augment.build(labels, c['seed'])], ignore_index=True)
    return df


def make_loader(df, c, vocab, shuffle=False):
    ids, mask = encode(df.text.tolist(), vocab, c['max_length'])
    y = torch.tensor(df.label.to_numpy(), dtype=torch.long)
    return DataLoader(TensorDataset(ids, mask, y), batch_size=c['batch_size'] if shuffle else c['eval_batch_size'],
                      shuffle=shuffle, generator=torch.Generator().manual_seed(c['seed']), pin_memory=torch.cuda.is_available())


def loader(split, c, vocab, shuffle=False):
    return make_loader(pd.read_csv(DATA / f'{split}.csv', keep_default_na=False), c, vocab, shuffle)


def objective(logits, y, focal, gamma):
    ce = torch.nn.functional.cross_entropy(logits.float(), y, reduction='none')
    return (((1 - torch.exp(-ce)) ** gamma) * ce).mean() if focal else ce.mean()


def sig(variant):
    files = ['configs/config.yaml', 'src/proposed_model.py',
             'src/train_proposed.py', 'src/augment.py', 'saved_models/preprocessors/split_hashes.json',
             'saved_models/preprocessors/vocab.json', 'saved_models/preprocessors/class_map.json']
    if lab4_config.variants()[variant]['glove']:
        files += [str(P()['vocab'].relative_to(ROOT)), str(P()['init'].relative_to(ROOT))]
    out = {k: sha(ROOT / k) for k in files}
    out['lab4_config:' + lab4_config.config_path().name] = sha(lab4_config.config_path())
    return out


def manifest():
    return json.loads(MANIFEST.read_text(encoding='utf-8'))


def key(variant):
    return f'{lab4_config.tag()}_{variant}'


def save_metrics(name, model, te, device, entry, labels):
    out = P()['out']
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
    pd.DataFrame(cm, index=names, columns=names).to_csv(out / f'{name}_confusion.csv')
    np.savez_compressed(out / f'{name}_probabilities.npz', y=y, probabilities=p)
    df = pd.read_csv(DATA / 'test.csv', keep_default_na=False)
    df['prediction'] = [names[i] for i in pred]
    df['confidence'] = p.max(1)
    df.to_csv(out / f'{name}_predictions.csv', index=False)
    dump(res, out / f'{name}_metrics.json')
    return res


def train(variant):
    c, s, labels, device = context()
    paths = P()
    for d in (paths['out'], paths['abl'], paths['proposed']):
        d.mkdir(parents=True, exist_ok=True)
    flags = lab4_config.variants()[variant]
    vocab, meta, init, glove_mask = variant_setup(variant, c, labels)
    path = paths['abl'] / f'{variant}.safetensors'
    old = manifest().get(key(variant), {})
    if path.exists() and old.get('signature') == sig(variant) and old.get('sha256') == sha(path) and (paths['out'] / f'{variant}_history.csv').exists():
        print('Verified existing checkpoint:', variant, flush=True)
    else:
        seed_all(c['seed'])
        model = make_model(meta, variant, flags)
        if init is not None:
            model.embedding.weight.data.copy_(init)  # pretrained GloVe vectors
            if flags.get('oov_trainable') and glove_mask is not None:
                # Keep real GloVe rows fixed; let rows of training words without a GloVe vector (mostly typos) learn.
                keep = glove_mask.bool().to(device)
                model.embedding.weight.register_hook(lambda g: g.masked_fill(keep[:, None], 0))
        model.to(device)
        train_df = training_frame(flags, labels, c)
        tr = make_loader(train_df, c, vocab, True)
        va = loader('val', c, vocab)
        emb = [model.embedding.weight] if model.embedding.weight.requires_grad else []
        rest = [p for n, p in model.named_parameters() if p.requires_grad and n != 'embedding.weight']
        groups = [dict(params=rest, weight_decay=c['weight_decay'])] + ([dict(params=emb, weight_decay=0.0)] if emb else [])
        opt = torch.optim.AdamW(groups, lr=s['learning_rate'])
        best, stale, best_epoch, history = -1, 0, 0, []
        print(f'\n{variant} on {device}: {len(train_df):,} training samples, '
              f'{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable / '
              f'{sum(p.numel() for p in model.parameters()):,} total parameters, vocab {len(vocab):,}', flush=True)
        for epoch in range(1, s['max_epochs'] + 1):
            model.train(); total = 0.; correct = 0; n = 0
            for ids, mask, y in tr:
                ids, mask, y = ids.to(device), mask.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(ids, mask)
                loss = objective(logits, y, flags['focal'], s['gamma'])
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
            pd.DataFrame(history).to_csv(paths['out'] / f'{variant}_history.csv', index=False)
            print(variant, json.dumps(row), flush=True)
            if sc['macro_f1'] > best + 1e-6:
                best, best_epoch, stale = sc['macro_f1'], epoch, 0
                save_file({k: t.detach().cpu().contiguous().clone() for k, t in model.state_dict().items()}, str(path))
            else:
                stale += 1
            if stale >= s['patience']:
                print('Early stopping', flush=True)
                break
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if flags.get('oov_trainable') and glove_mask is not None and flags['glove']:
            trainable -= int(glove_mask.sum()) * meta['embedding_dim']  # frozen GloVe rows are not trained
        entry = dict(filename=path.relative_to(ROOT).as_posix(),
                     parameter_count=sum(p.numel() for p in model.parameters()), trainable_parameter_count=trainable,
                     size_mb=path.stat().st_size / 1e6, best_val_epoch=best_epoch, best_val_macro_f1=best,
                     epochs_run=len(history), training_samples=len(train_df), framework=f'PyTorch {torch.__version__}',
                     sha256=sha(path), signature=sig(variant), variant=flags, vocab_file=meta['vocab_file'],
                     experiment=lab4_config.tag(), reloaded=False)
        entries = manifest(); entries[key(variant)] = entry; dump(entries, MANIFEST)
        del model, opt, tr, va; gc.collect()

    # Reload the saved checkpoint in a fresh model and evaluate it on the locked test set.
    entry = manifest()[key(variant)]
    assert sha(path) == entry['sha256']
    model = make_model(meta, variant, flags)
    model.load_state_dict(load_file(str(path)), strict=True)
    model.to(device).eval()
    te = loader('test', c, vocab)
    res = save_metrics(variant, model, te, device, entry, labels)
    entry['reloaded'] = True
    entries = manifest(); entries[key(variant)] = entry
    if variant == 'full':
        dest = paths['proposed'] / 'best_model.safetensors'
        shutil.copyfile(path, dest)
        vocab_path = PRE / meta['vocab_file']
        deployment = dict(meta, variant='full', experiment=lab4_config.tag(),
                          checkpoint=dest.relative_to(ROOT).as_posix(), checkpoint_sha256=sha(dest),
                          vocab_sha256=sha(vocab_path), class_map_sha256=sha(PRE / 'class_map.json'))
        dump(deployment, paths['deploy'])
        entries[paths['proposed_key']] = dict(entry, filename=dest.relative_to(ROOT).as_posix(), sha256=sha(dest))
    dump(entries, MANIFEST)
    print(json.dumps(res, indent=2), flush=True)
    del model, te; gc.collect()
    if device.type == 'cuda':
        torch.cuda.empty_cache()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--variant', choices=list(lab4_config.variants()), default='full')
    train(p.parse_args().variant)
