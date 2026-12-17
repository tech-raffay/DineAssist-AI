"""Build the Lab 4 GloVe vocabulary and embedding table (training data + pretrained vectors only).

Lab 3 found that the lightweight models fail on the two custom intents because test queries
use words that never occur in the 6,400 training samples ('purchase', 'served', 'minute').
The Lab 3 vocabulary only contains training words, so these become <UNK>.

This step builds a larger vocabulary for HybridNet:
  1. every token in the training subset (train_used.csv) and, for v2, the training-only augmentation, and
  2. the most frequent `top_k` words of GloVe 6B (Wikipedia + Gigaword, 100d, PDDL licence).
Validation and test data are never read here. Training tokens missing from GloVe get a small
fixed random vector (seed 42); <PAD> and <UNK> are zero vectors. `glove_mask` marks the rows that
hold real GloVe vectors (v2 keeps those frozen and trains the others).

Outputs (saved_models/preprocessors/, prefixed with the experiment tag, e.g. lab4_ or lab4v2_):
  <tag>_vocab.json               token -> id
  <tag>_glove_init.safetensors   'embedding' (n_vocab, dim) float32 and 'glove_mask' (n_vocab,) uint8
  <tag>_glove.json               source, checksum and coverage statistics

Set GLOVE_ZIP=/path/to/glove.6B.zip to use a local copy instead of downloading.
"""
import io, json, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file
from src.data_pipeline import ROOT, PRE, DATA, config, dump, sha
from src.proposed_model import tokenize
from src import lab4_config, augment


def settings():
    return lab4_config.settings()['glove']


def glove_zip(g):
    local = os.environ.get('GLOVE_ZIP')
    if local:
        return Path(local)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=g['repo_id'], filename=g['filename']))


def training_texts():
    texts = pd.read_csv(DATA / 'train_used.csv', keep_default_na=False).text.tolist()
    if any(v.get('augment') for v in lab4_config.variants().values()):
        labels = json.loads((PRE / 'class_map.json').read_text(encoding='utf-8'))
        texts += augment.build(labels, config()['seed']).text.tolist()
    return texts


def build(force=False):
    g = settings()
    P = lab4_config.paths()
    VOCAB, INIT, INFO = P['vocab'], P['init'], P['info']
    texts = training_texts()
    texts_sha = sha_text('\n'.join(texts))
    if not force and VOCAB.exists() and INIT.exists() and INFO.exists():
        info = json.loads(INFO.read_text(encoding='utf-8'))
        if info.get('settings') == g and info.get('training_texts_sha256') == texts_sha and info.get('vocab_sha256') == sha(VOCAB):
            print('GloVe vocabulary already built and verified:', info['n_vocab'], 'tokens', flush=True)
            return info

    train_tokens = sorted({t for text in texts for t in tokenize(text)})
    wanted = set(train_tokens)

    path = glove_zip(g)
    print('Reading', g['member'], 'from', path, flush=True)
    top, train_vecs = [], {}
    with zipfile.ZipFile(path) as z, z.open(g['member']) as raw:
        for rank, line in enumerate(io.TextIOWrapper(raw, encoding='utf-8')):
            word, *values = line.rstrip().split(' ')
            if len(values) != g['dim']:
                continue
            if rank < g['top_k']:
                top.append((word, values))
            if word in wanted:
                train_vecs[word] = values

    vocab = {'<PAD>': 0, '<UNK>': 1}
    vectors = [np.zeros(g['dim'], np.float32), np.zeros(g['dim'], np.float32)]
    mask = [0, 0]
    rng = np.random.default_rng(config()['seed'])
    missing = []
    for t in train_tokens:
        vocab[t] = len(vocab)
        if t in train_vecs:
            vectors.append(np.asarray(train_vecs[t], np.float32)); mask.append(1)
        else:
            missing.append(t)
            vectors.append(rng.normal(0, 0.1, g['dim']).astype(np.float32)); mask.append(0)
    for word, values in top:
        if word not in vocab:
            vocab[word] = len(vocab)
            vectors.append(np.asarray(values, np.float32)); mask.append(1)

    matrix = torch.from_numpy(np.stack(vectors))
    PRE.mkdir(parents=True, exist_ok=True)
    dump(vocab, VOCAB)
    save_file({'embedding': matrix.contiguous(), 'glove_mask': torch.tensor(mask, dtype=torch.uint8)}, str(INIT))
    info = dict(settings=g, tag=lab4_config.tag(), source_sha256=sha(path), training_texts_sha256=texts_sha,
                training_texts=len(texts), vocab_sha256=sha(VOCAB), init_sha256=sha(INIT), n_vocab=len(vocab),
                dim=g['dim'], glove_rows=int(sum(mask)), training_tokens=len(train_tokens),
                training_tokens_without_glove_vector=len(missing), missing_examples=missing[:30],
                licence='GloVe: Public Domain Dedication and License (PDDL) 1.0',
                note='Built from training data (and training-only augmentation) and GloVe only; validation and test data are not read.')
    dump(info, INFO)
    print(json.dumps({k: v for k, v in info.items() if k != 'missing_examples'}, indent=2), flush=True)
    return info


def sha_text(s):
    import hashlib
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--force', action='store_true')
    build(p.parse_args().force)
