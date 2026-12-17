"""Build the Lab 4 GloVe vocabulary and embedding table (training data + pretrained vectors only).

Lab 3 found that the lightweight models fail on the two custom intents because test queries
use words that never occur in the 6,400 training samples ('purchase', 'served', 'minute').
The Lab 3 vocabulary only contains training words, so these become <UNK>.

This step builds a larger vocabulary for HybridNet:
  1. every token in the training subset (train_used.csv), and
  2. the most frequent `top_k` words of GloVe 6B (Wikipedia + Gigaword, 100d, PDDL licence).
Validation and test data are never read here. Training tokens missing from GloVe get a small
fixed random vector (seed 42); <PAD> and <UNK> are zero vectors.

Outputs (saved_models/preprocessors/):
  lab4_vocab.json               token -> id
  lab4_glove_init.safetensors   (n_vocab, dim) float32 initial embedding table
  lab4_glove.json               source, checksum and coverage statistics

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

VOCAB = PRE / 'lab4_vocab.json'
INIT = PRE / 'lab4_glove_init.safetensors'
INFO = PRE / 'lab4_glove.json'


def settings():
    return json.loads((ROOT / 'configs/lab4.json').read_text())['glove']


def glove_zip(g):
    local = os.environ.get('GLOVE_ZIP')
    if local:
        return Path(local)
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id=g['repo_id'], filename=g['filename']))


def build(force=False):
    g = settings()
    train_sha = sha(DATA / 'train_used.csv')
    if not force and VOCAB.exists() and INIT.exists() and INFO.exists():
        info = json.loads(INFO.read_text())
        if info.get('settings') == g and info.get('train_used_sha256') == train_sha and info.get('vocab_sha256') == sha(VOCAB):
            print('GloVe vocabulary already built and verified:', info['n_vocab'], 'tokens', flush=True)
            return info

    train = pd.read_csv(DATA / 'train_used.csv', keep_default_na=False)
    train_tokens = sorted({t for text in train.text for t in tokenize(text)})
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
    rng = np.random.default_rng(config()['seed'])
    missing = []
    for t in train_tokens:
        vocab[t] = len(vocab)
        if t in train_vecs:
            vectors.append(np.asarray(train_vecs[t], np.float32))
        else:
            missing.append(t)
            vectors.append(rng.normal(0, 0.1, g['dim']).astype(np.float32))
    for word, values in top:
        if word not in vocab:
            vocab[word] = len(vocab)
            vectors.append(np.asarray(values, np.float32))

    matrix = torch.from_numpy(np.stack(vectors))
    PRE.mkdir(parents=True, exist_ok=True)
    dump(vocab, VOCAB)
    save_file({'embedding': matrix.contiguous()}, str(INIT))
    info = dict(settings=g, source_sha256=sha(path), train_used_sha256=train_sha, vocab_sha256=sha(VOCAB),
                init_sha256=sha(INIT), n_vocab=len(vocab), dim=g['dim'], training_tokens=len(train_tokens),
                training_tokens_without_glove_vector=len(missing), missing_examples=missing[:30],
                licence='GloVe: Public Domain Dedication and License (PDDL) 1.0',
                note='Built from training data and GloVe only; validation and test data are not read.')
    dump(info, INFO)
    print(json.dumps({k: v for k, v in info.items() if k != 'missing_examples'}, indent=2), flush=True)
    return info


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--force', action='store_true')
    build(p.parse_args().force)
