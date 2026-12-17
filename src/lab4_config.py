"""Which Lab 4 experiment is active, and where its files live.

configs/lab4.json    -> tag 'lab4'   (original HybridNet; file names unchanged)
configs/lab4_v2.json -> tag 'lab4v2' (HybridNet v2; separate files, v1 results stay untouched)
Select with the environment variable DINEASSIST_LAB4_CONFIG (run_project.py sets it from --config).
"""
import json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRE = ROOT / 'saved_models/preprocessors'
EXP = ROOT / 'experiments'

V1_VARIANTS = {
    'full':              dict(cnn=True,  attention=True,  focal=True,  glove=True),
    'without_attention': dict(cnn=True,  attention=False, focal=True,  glove=True),
    'without_cnn':       dict(cnn=False, attention=True,  focal=True,  glove=True),
    'without_focal':     dict(cnn=True,  attention=True,  focal=False, glove=True),
    'without_glove':     dict(cnn=True,  attention=True,  focal=True,  glove=False),
}


def config_path():
    return Path(os.environ.get('DINEASSIST_LAB4_CONFIG') or ROOT / 'configs/lab4.json')


def settings():
    return json.loads(config_path().read_text(encoding='utf-8'))


def tag():
    return settings().get('tag', 'lab4')


def variants():
    v = settings().get('variants')
    if v:
        return v
    return {k: dict(f, augment=False, oov_trainable=False) for k, f in V1_VARIANTS.items()}


def paths(t=None):
    t = t or tag()
    v1 = t == 'lab4'
    return dict(
        out=EXP / t,
        abl=ROOT / 'saved_models' / ('ablations' if v1 else f'ablations_{t}'),
        proposed=ROOT / 'saved_models' / ('proposed' if v1 else f'proposed_{t}'),
        vocab=PRE / f'{t}_vocab.json',
        init=PRE / f'{t}_glove_init.safetensors',
        info=PRE / f'{t}_glove.json',
        deploy=PRE / f'{t}_model.json',
        proposed_key='proposed' if v1 else f'proposed_{t}',
    )
