"""Single-factor ablation, matched baseline re-evaluation, challenge set and report evidence.

Works for the active experiment from src/lab4_config.py ('lab4' or 'lab4v2'); outputs are prefixed with its tag.
"""
import argparse, gc, json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from safetensors.torch import load_file
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from src.data_pipeline import ROOT, PRE, EXP, config, verify_splits, dump
from src.baselines.train_baselines import reload_model, loader as baseline_loader, get_manifest
from src.baselines.models import encode as baseline_encode
from src.train_proposed import save_metrics, train, variant_setup, context
from src.proposed_model import tokenize, encode, make_model
from src.inference import ModelPredictor
from src import lab4_config

BASE = ['textcnn', 'bilstm', 'distilbert', 'roberta']
MAIN = BASE + ['full']
CUSTOM = ['check_item_availability', 'check_item_price']
CHALLENGE = ROOT / 'challenge/food_mention_queries.csv'
REFS = ['Gupta et al. (2024); Muhammad et al. (2024)', 'Jbene et al. (2025); Muhammad et al. (2024)',
        'Jbene et al. (2025); Sofia et al. (2025)', 'Jbene et al. (2025); Wang et al. (2024)']


def T():
    return lab4_config.tag()


def OUT():
    return lab4_config.paths()['out']


def VARIANTS():
    return lab4_config.variants()


def readmetric(n):
    return json.loads((OUT() / f'{n}_metrics.json').read_text(encoding='utf-8'))


def rebenchmark():
    OUT().mkdir(parents=True, exist_ok=True); verify_splits()
    for n in BASE:
        model, tok, c, vocab, labels, device = reload_model(n)
        te = baseline_loader('test', c, vocab, tok)
        save_metrics(n, model, te, device, get_manifest()[n], labels)
        print('Re-evaluated', n, flush=True)
        del model, te; gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def custom_intent_recall():
    """Recall on the two project-specific intents."""
    rows = []
    for n in MAIN + [k for k in VARIANTS() if k != 'full']:
        df = pd.read_csv(OUT() / f'{n}_predictions.csv', keep_default_na=False)
        row = dict(model=n)
        for c in CUSTOM:
            s = df[df.intent == c]
            row[f'{c}_recall'] = float((s.prediction == c).mean()); row[f'{c}_support'] = len(s)
        rows.append(row)
    t = pd.DataFrame(rows); t.to_csv(EXP / f'{T()}_custom_intent_recall.csv', index=False); print(t.to_string(index=False))


@torch.inference_mode()
def challenge_eval():
    """Hand-written queries that mention food items in many intents (not used for training or tuning).

    shortcut_rate = share of non-custom queries wrongly predicted as availability/price."""
    ch = pd.read_csv(CHALLENGE, keep_default_na=False)
    c, s, labels, device = context()
    names = {v: k for k, v in labels.items()}
    preds = {}
    for n in BASE:
        model, tok, cc, vocab, _, dev = reload_model(n)
        ids, mask = baseline_encode(ch.text.tolist(), cc, vocab, tok)
        p = model(ids.to(dev), mask.to(dev)).float().softmax(-1).cpu()
        preds[n] = [names[int(i)] for i in p.argmax(1)]
        del model; gc.collect()
    for v in VARIANTS():
        vocab, meta, _, _ = variant_setup(v, c, labels)
        model = make_model(meta, v, VARIANTS()[v])
        model.load_state_dict(load_file(str(lab4_config.paths()['abl'] / f'{v}.safetensors')), strict=True)
        model.to(device).eval()
        ids, mask = encode(ch.text.tolist(), vocab, c['max_length'])
        p = model(ids.to(device), mask.to(device)).float().softmax(-1).cpu()
        preds[v] = [names[int(i)] for i in p.argmax(1)]
    rows = []
    neg = ~ch.intent.isin(CUSTOM)
    for n, pr in preds.items():
        pr = pd.Series(pr)
        rows.append(dict(model=n, accuracy=float((pr == ch.intent).mean()),
                         non_custom_queries=int(neg.sum()),
                         shortcut_rate=float(pr[neg].isin(CUSTOM).mean()),
                         custom_query_recall=float((pr[~neg] == ch.intent[~neg]).mean())))
    t = pd.DataFrame(rows); t.to_csv(EXP / f'{T()}_challenge_results.csv', index=False)
    detail = ch.copy()
    for n, pr in preds.items():
        detail[n] = pr
    detail.to_csv(OUT() / 'challenge_predictions.csv', index=False)
    print(t.to_string(index=False))


def failure_cases(predictor):
    """Five real test errors of the proposed model, one per (true, predicted) pair, most confident first."""
    v3 = json.loads((PRE / 'vocab.json').read_text(encoding='utf-8'))
    vp = predictor.vocab
    cases = []
    df = pd.read_csv(OUT() / 'full_predictions.csv', keep_default_na=False)
    bad = df[df.intent != df.prediction].sort_values(['confidence', 'row_id'], ascending=[False, True])
    bad = bad.drop_duplicates(['intent', 'prediction'])
    for _, r in bad.head(5).iterrows():
        ts = tokenize(r.text)
        unknown = [t for t in ts if t not in vp]
        a = predictor.predict(r.text)['explanation']['tokens']
        top = sorted(a, key=lambda x: x['probability_drop'], reverse=True)[:3]
        why = (f'Out-of-vocabulary tokens: {", ".join(unknown[:8])}.' if unknown else
               f'Wording overlaps between {r.intent} and {r.prediction}; most influential tokens listed.')
        cases.append(dict(model='full', row_id=r.row_id, query=r.text, true_intent=r.intent, predicted_intent=r.prediction,
                          confidence=r.confidence, root_cause_hypothesis=why,
                          top_occlusion_tokens=', '.join(f"{t['token']} ({t['probability_drop']:+.3f})" for t in top)))
    pd.DataFrame(cases).to_csv(EXP / f'{T()}_failure_cases.csv', index=False)
    print(pd.DataFrame(cases).to_string(index=False))


def plot_all():
    verify_splits()
    pdir = OUT() / 'plots'; pdir.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.tight_layout(); fig.savefig(pdir / name, dpi=240, bbox_inches='tight'); plt.close(fig)

    label = 'DineAssist HybridNet v2' if T() != 'lab4' else 'DineAssist HybridNet'
    master = pd.DataFrame([readmetric(n) for n in MAIN])
    master['category'] = ['Baseline'] * len(BASE) + ['Proposed']
    master['research_ref'] = REFS + [f'{label} (ours)']
    master['model'] = master.model.replace({'full': label})
    master.to_csv(EXP / f'{T()}_master_comparison.csv', index=False)
    V = VARIANTS()
    ab = pd.DataFrame([readmetric(n) for n in V]); full = ab.iloc[0]
    ab['delta_macro_f1_pp'] = (ab.macro_f1 - full.macro_f1) * 100
    ab['delta_accuracy_pp'] = (ab.accuracy - full.accuracy) * 100
    ab['delta_latency_ms'] = ab.latency_ms - full.latency_ms
    for f in ['cnn', 'attention', 'focal', 'glove', 'augment', 'oov_trainable']:
        ab[f] = ab.model.map(lambda n: V[n].get(f, False))
    ab.to_csv(EXP / f'{T()}_ablation_table.csv', index=False)
    custom_intent_recall()
    print(master.to_string(index=False)); print(ab.to_string(index=False))
    fig, ax = plt.subplots(figsize=(8, 4)); ax.bar(ab.model, ab.delta_macro_f1_pp); ax.axhline(0, color='black', lw=.8)
    ax.set(ylabel='Macro-F1 difference (percentage points)', title='Ablation: variant minus full model'); ax.tick_params(axis='x', rotation=15); save(fig, 'ablation_delta.png')
    fig, ax = plt.subplots(figsize=(7, 5)); ax.scatter(master.latency_ms, master.macro_f1 * 100)
    for r in master.itertuples():
        ax.annotate(r.model, (r.latency_ms, r.macro_f1 * 100), xytext=(4, 5), textcoords='offset points', fontsize=8)
    ax.set(xlabel='Forward latency (ms/sample)', ylabel='Macro-F1 (%)', title='Accuracy–latency trade-off'); save(fig, 'tradeoff.png')
    for n in MAIN:
        cm = pd.read_csv(OUT() / f'{n}_confusion.csv', index_col=0); a = cm.to_numpy(); norm = a / np.maximum(a.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(13, 11)); im = ax.imshow(norm, vmin=0, vmax=1, cmap='Blues')
        ax.set_xticks(range(len(cm)), cm.columns, rotation=90, fontsize=8); ax.set_yticks(range(len(cm)), cm.index, fontsize=8)
        ax.set(title=f'{n}: normalized confusion matrix', xlabel='Predicted intent', ylabel='True intent'); fig.colorbar(im, ax=ax); save(fig, f'{n}_confusion.png')
    for kind in ['roc', 'pr']:
        fig, ax = plt.subplots(figsize=(7, 5))
        for n in MAIN:
            z = np.load(OUT() / f'{n}_probabilities.npz'); p = z['probabilities']; h = np.eye(p.shape[1])[z['y']].ravel(); q = p.ravel()
            if kind == 'roc':
                x, y, _ = roc_curve(h, q); lab = f'{n} ({auc(x, y):.4f})'; ax.set(xlabel='False-positive rate', ylabel='True-positive rate')
            else:
                y, x, _ = precision_recall_curve(h, q); lab = f'{n} ({average_precision_score(h, q):.4f})'; ax.set(xlabel='Recall', ylabel='Precision')
            ax.plot(x, y, label=lab)
        ax.set_title(f'Micro-averaged {kind.upper()} (table uses macro metrics)'); ax.legend(fontsize=8); save(fig, f'{kind}_curves.png')
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for n in V:
        h = pd.read_csv(OUT() / f'{n}_history.csv'); axes[0].plot(h.epoch, h.val_cross_entropy, 'o-', label=n); axes[1].plot(h.epoch, h.val_macro_f1, 'o-', label=n)
    axes[0].set(title='Validation cross-entropy', xlabel='Epoch'); axes[1].set(title='Validation macro-F1', xlabel='Epoch'); axes[1].legend(fontsize=7); save(fig, 'validation_curves.png')
    predictor = ModelPredictor(tag=T())
    failure_cases(predictor)
    queries = ['Could you tell me if the garlic bread is still available this evening?', 'What would the chicken wrap cost me today?',
               'I did not like the pizza']
    out = []
    for i, q in enumerate(queries):
        result = predictor.predict(q); out.append(dict(query=q, **result)); ts = result['explanation']['tokens']
        fig, ax = plt.subplots(figsize=(8, 3.2)); ax.barh(range(len(ts)), [t['probability_drop'] for t in ts])
        ax.set_yticks(range(len(ts)), [t['token'] for t in ts]); ax.invert_yaxis(); ax.axvline(0, color='black', lw=.7)
        ax.set(title=result['prediction'], xlabel='Predicted-class probability change after UNK replacement'); save(fig, f'xai_{i + 1}.png')
    dump(out, OUT() / 'inference_examples.json')
    print(json.dumps(out, indent=2))
    challenge_eval()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--action', choices=['baselines', 'train', 'report', 'challenge', 'all'], default='all')
    a = p.parse_args().action
    if a in ['baselines', 'all']:
        rebenchmark()
    if a in ['train', 'all']:
        for n in VARIANTS():
            train(n)
    if a in ['report', 'all']:
        plot_all()
    if a == 'challenge':
        challenge_eval()
