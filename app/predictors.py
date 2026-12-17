"""Model registry for the web app: loads saved weights once and predicts. No training code, no dataset access."""
import json
import logging
import threading
import time
from pathlib import Path

import torch
import yaml
from safetensors.torch import load_file

from src.baselines.models import build, encode
from src.data_pipeline import sha, tokens
from src.inference import ModelPredictor, _sha
from src.proposed_model import encode as hybrid_encode, tokenize

log = logging.getLogger('dineassist')

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / 'saved_models/preprocessors'
MANIFEST = ROOT / 'saved_models/weights_manifest.json'

# Experiment of the deployed HybridNet: v2 ('lab4v2') once its artifacts exist, otherwise v1 ('lab4').
TAG = 'lab4v2' if (PRE / 'lab4v2_model.json').exists() else 'lab4'
HYBRID_NAME = 'DineAssist HybridNet v2' if TAG == 'lab4v2' else 'DineAssist HybridNet'

LOW_CONFIDENCE = 0.60
OCCLUSION_BATCH = 16
# model id -> (display name, kind, key in weights_manifest.json)
MODELS = {
    'hybridnet': (HYBRID_NAME, 'proposed', 'proposed' if TAG == 'lab4' else f'proposed_{TAG}'),
    'textcnn': ('TextCNN', 'baseline', 'textcnn'),
    'bilstm': ('BiLSTM', 'baseline', 'bilstm'),
    'distilbert': ('DistilBERT', 'baseline', 'distilbert'),
    'roberta': ('RoBERTa', 'baseline', 'roberta'),
}


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def top3(probabilities, labels):
    values, ids = probabilities.topk(3)
    return [dict(intent=labels[int(i)], probability=float(v)) for v, i in zip(values, ids)]


class HybridPredictor:
    """Wraps src.inference.ModelPredictor and adds the top-3 list the UI needs."""

    def __init__(self):
        self.inner = ModelPredictor(device='cpu', tag=TAG)
        self.max_length = self.inner.meta['max_length']

    @torch.inference_mode()
    def predict(self, text):
        out = self.inner.predict(text)
        ids, mask = hybrid_encode([text], self.inner.vocab, self.max_length)
        probabilities = self.inner.model(ids, mask).softmax(-1)[0]
        return dict(
            prediction=out['prediction'], confidence=out['confidence'], latency_ms=out['latency_ms'],
            top3=top3(probabilities, self.inner.labels),
            tokens=[dict(token=t['token'], score=t['probability_drop'], in_vocabulary=t['in_vocabulary'])
                    for t in out['explanation']['tokens']],
            truncated=len(tokenize(text)) > self.max_length)


class BaselinePredictor:
    """One Lab 3 baseline rebuilt from its saved weights and the saved preprocessing files."""

    def __init__(self, name, manifest):
        entry = manifest[name]
        weights = ROOT / entry['filename']
        if not weights.exists():
            raise FileNotFoundError(f'{weights.name} is not downloaded; run scripts/download_weights.py')
        if sha(weights) != entry['sha256']:
            raise ValueError(f'Checksum mismatch: {weights.name}')
        for file in ('vocab', 'class_map'):
            if _sha(PRE / f'{file}.json') != entry['signature'][f'{file}_sha256']:
                raise ValueError(f'Checksum mismatch: {file}.json')
        self.config = yaml.safe_load((ROOT / 'configs/config.yaml').read_text(encoding='utf-8'))
        self.vocab = read_json(PRE / 'vocab.json')
        class_map = read_json(PRE / 'class_map.json')
        self.labels = {v: k for k, v in class_map.items()}
        self.max_length = self.config['max_length']
        self.model, self.tokenizer = build(name, self.config, self.vocab, class_map, PRE / name, pretrained=False)
        self.model.load_state_dict(load_file(str(weights)), strict=True)
        self.model.eval()

    @torch.inference_mode()
    def predict(self, text):
        ids, mask = encode([text], self.config, self.vocab, self.tokenizer)
        start = time.perf_counter()
        logits = self.model(ids, mask)
        latency = (time.perf_counter() - start) * 1000
        probabilities = logits.softmax(-1)[0]
        k = int(probabilities.argmax())
        confidence = float(probabilities[k])
        pieces, positions, truncated = self._pieces(text)
        return dict(
            prediction=self.labels[k], confidence=confidence, latency_ms=latency,
            top3=top3(probabilities, self.labels),
            tokens=self._occlude(ids, mask, pieces, positions, k, confidence),
            truncated=truncated)

    def _pieces(self, text):
        """Return [(token, in_vocabulary)], their positions in the input tensor, and whether text was cut."""
        if self.tokenizer is None:
            words = tokens(text)
            pieces = [(w, w in self.vocab) for w in words[:self.max_length]] or [('[UNK]', False)]
            return pieces, list(range(len(pieces))), len(words) > self.max_length
        full = self.tokenizer(text, return_offsets_mapping=True, return_special_tokens_mask=True,
                              truncation=True, max_length=self.max_length, return_overflowing_tokens=True)
        pieces, positions = [], []
        for i, special in enumerate(full['special_tokens_mask'][0]):
            if not special:
                start, end = full['offset_mapping'][0][i]
                pieces.append((text[start:end], full['input_ids'][0][i] != self.tokenizer.unk_token_id))
                positions.append(i)
        return pieces, positions, len(full['input_ids']) > 1

    def _occlude(self, ids, mask, pieces, positions, k, confidence):
        """Replace one token at a time with UNK (or the transformer's mask token) and measure the probability drop."""
        blank = 1 if self.tokenizer is None else self.tokenizer.mask_token_id
        length = int(mask.sum())  # padding is masked out, so it can be dropped to save CPU time
        rows = ids[:, :length].repeat(len(positions), 1)
        rows[torch.arange(len(positions)), torch.tensor(positions, dtype=torch.long)] = blank
        scores = []
        for batch in rows.split(OCCLUSION_BATCH):
            other = self.model(batch, torch.ones_like(batch)).softmax(-1)[:, k]
            scores.extend((confidence - other).tolist())
        return [dict(token=t, score=s, in_vocabulary=known) for (t, known), s in zip(pieces, scores)]


class Registry:
    """Every model, loaded once at startup. A model that cannot be loaded is listed as unavailable."""

    def __init__(self):
        manifest = read_json(MANIFEST)
        self.predictors, self.errors = {}, {}
        self.lock = threading.Lock()  # one inference at a time keeps the measured latencies comparable
        for model_id, (_, kind, _) in MODELS.items():
            try:
                predictor = HybridPredictor() if kind == 'proposed' else BaselinePredictor(model_id, manifest)
                predictor.predict('is zinger burger available')  # warm-up, so the first live latency is realistic
                self.predictors[model_id] = predictor
                log.info('Loaded %s', model_id)
            except FileNotFoundError as error:
                self.errors[model_id] = 'Weights are not downloaded.'
                log.warning('%s unavailable: %s', model_id, error)
            except Exception:
                self.errors[model_id] = 'The saved model could not be loaded.'
                log.exception('%s unavailable', model_id)

    def predict(self, model_id, text):
        with self.lock:
            out = self.predictors[model_id].predict(text)
        notes = []
        if not any(t['in_vocabulary'] for t in out['tokens']):
            notes.append('None of these words are in the model vocabulary, so this prediction is not reliable.')
        if out['truncated']:
            notes.append(f'Only the first {self.predictors[model_id].max_length} tokens were used.')
        return dict(model=model_id, prediction=out['prediction'], confidence=out['confidence'],
                    latency_ms=out['latency_ms'], low_confidence=out['confidence'] < LOW_CONFIDENCE,
                    top3=out['top3'], explanation=dict(tokens=out['tokens']), notes=notes)
