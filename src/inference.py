"""Deployment-only predictor: loads the saved model and preprocessing artifacts, never a dataset.

Usage: python src/inference.py "Is zinger burger available today?"
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import torch
from safetensors.torch import load_file
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.proposed_model import make_model, encode, tokenize


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ModelPredictor:
    """Loads the deployed HybridNet. `tag` picks the experiment: 'lab4v2' (default when present) or 'lab4'."""

    def __init__(self, root=None, device=None, tag=None):
        self.root = Path(root or Path(__file__).resolve().parents[1])
        pre = self.root / 'saved_models/preprocessors'
        tag = tag or os.environ.get('DINEASSIST_MODEL_TAG') or ('lab4v2' if (pre / 'lab4v2_model.json').exists() else 'lab4')
        self.tag = tag
        self.meta = json.loads((pre / f'{tag}_model.json').read_text(encoding='utf-8'))
        path = self.root / self.meta.get('checkpoint', 'saved_models/proposed/best_model.safetensors')
        vocab_path = pre / self.meta.get('vocab_file', 'vocab.json')
        for file, key in [(path, 'checkpoint_sha256'), (vocab_path, 'vocab_sha256'), (pre / 'class_map.json', 'class_map_sha256')]:
            assert _sha(file) == self.meta[key], f'Artifact checksum mismatch: {file.name}'
        self.vocab = json.loads(vocab_path.read_text(encoding='utf-8'))
        self.labels = {v: k for k, v in json.loads((pre / 'class_map.json').read_text(encoding='utf-8')).items()}
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.model = make_model(self.meta, self.meta['variant'])
        self.model.load_state_dict(load_file(str(path)), strict=True)
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, raw_input):
        tokens = tokenize(raw_input)[:self.meta['max_length']] or ['[UNK]']
        ids, mask = encode([raw_input], self.vocab, self.meta['max_length'])
        ids, mask = ids.to(self.device), mask.to(self.device)
        sync = (lambda: torch.cuda.synchronize()) if self.device.type == 'cuda' else (lambda: None)
        sync(); t = time.perf_counter()
        logits, attention = self.model(ids, mask, return_attention=True)
        sync(); ms = (time.perf_counter() - t) * 1000
        p = logits.softmax(-1)[0]
        k = int(p.argmax()); base = float(p[k]); length = len(tokens)
        # Token occlusion: replace one token at a time with <UNK> and measure the drop in the predicted class probability.
        occluded = ids.repeat(length, 1)
        idx = torch.arange(length, device=self.device)
        occluded[idx, idx] = 1
        other = self.model(occluded, mask.repeat(length, 1)).softmax(-1)[:, k]
        drops = (base - other).cpu().tolist()
        attrs = [dict(token=tok, in_vocabulary=tok in self.vocab, probability_drop=float(drops[i]),
                      attention_weight=float(attention[0, i])) for i, tok in enumerate(tokens)]
        return dict(prediction=self.labels[k], confidence=base, latency_ms=ms,
                    explanation=dict(method='Replace one token with UNK and measure predicted-class probability drop; '
                                            'a local sensitivity explanation, not causal proof', tokens=attrs))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('query', nargs='?', default='Could you tell me if the garlic bread is still available this evening?')
    a = p.parse_args()
    print(json.dumps(ModelPredictor().predict(a.query), indent=2))
