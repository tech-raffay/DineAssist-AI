"""Launch the integrated Lab 3/4 project from any working directory."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ('textcnn', 'bilstm', 'distilbert', 'roberta')
SPLITS = ('train', 'val', 'test', 'train_used')

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def verify(root):
    pre = root/'saved_models/preprocessors'
    required = ['configs/config.yaml','src/metrics.py','saved_models/weights_manifest.json', 'saved_models/preprocessors/split_indices.json','saved_models/preprocessors/split_hashes.json','saved_models/preprocessors/vocab.json','saved_models/preprocessors/class_map.json']
    missing = [p for p in required if not (root/p).is_file()]
    if missing:
        raise ValueError('Missing original Lab 3 artifacts: '+', '.join(missing))
    hashes = json.loads((pre/'split_hashes.json').read_text())
    for name in SPLITS:
        p = root/'data'/f'{name}.csv'
        if not p.is_file() or sha(p) != hashes.get(name):
            raise ValueError(f'Missing or modified locked split: {p}')
    entries = json.loads((root/'saved_models/weights_manifest.json').read_text())
    signature = {'config_sha256':sha(root/'configs/config.yaml'),'split_sha256':sha(pre/'split_hashes.json'),'vocab_sha256':sha(pre/'vocab.json'),'class_map_sha256':sha(pre/'class_map.json')}
    for name in BASE:
        entry = entries.get(name,{})
        p = root/'saved_models/baselines'/f'{name}_best.safetensors'
        if entry.get('filename') != p.relative_to(root).as_posix() or not p.is_file() or sha(p) != entry.get('sha256') or entry.get('signature') != signature or not entry.get('reloaded'):
            raise ValueError(f'Missing or unverified original baseline: {name}. Run Lab 3 evaluation if needed.')
    for name in ('distilbert','roberta'):
        for f in ('config.json','tokenizer_config.json'):
            if not (pre/name/f).is_file(): raise ValueError(f'Missing offline transformer artifact: {name}/{f}')
    print('PASS: locked dataset hashes, baseline signatures and four checkpoint hashes verified.',flush=True)

def import_original(archive):
    # Accept the original Colab ZIP with flat or one-directory layout.
    with tempfile.TemporaryDirectory() as tmp:
        staging=Path(tmp)
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                if not (staging/n).resolve().is_relative_to(staging.resolve()): raise ValueError(f'Unsafe archive entry: {n}')
            z.extractall(staging)
        candidates=[p.parent.parent for p in staging.rglob('configs/config.yaml') if (p.parent.parent/'saved_models/weights_manifest.json').is_file()]
        if len(candidates)!=1: raise ValueError('Expected one original full Lab 3 project (not source starter/evidence ZIP).')
        source=candidates[0]; verify(source)
        # Keep Lab 4 source and configuration intact; import original verified Lab 3 files.
        if sha(source/'src/metrics.py') != sha(ROOT/'src/metrics.py'):
            raise ValueError('Original metrics.py differs from bundled Lab 3 code; review before comparing.')
        for name in ('data','saved_models','experiments'):
            if (source/name).is_dir(): shutil.copytree(source/name, ROOT/name, dirs_exist_ok=True)
        shutil.copy2(source/'configs/config.yaml',ROOT/'configs/config.yaml')
        verify(ROOT)

def run(*args):
    print('>',sys.executable,*args,flush=True)
    subprocess.run([sys.executable,*args],cwd=ROOT,check=True)

def export_evidence():
    import os
    cfg=Path(os.environ.get('DINEASSIST_LAB4_CONFIG') or ROOT/'configs/lab4.json'); tag=json.loads(cfg.read_text(encoding='utf-8')).get('tag','lab4')
    paths = sorted((ROOT/'experiments').glob(f'{tag}_*.csv'))
    paths += [ROOT/'saved_models/weights_manifest.json', ROOT/'saved_models/preprocessors/split_hashes.json',ROOT/f'saved_models/preprocessors/{tag}_glove.json',cfg]
    paths += [p for p in (ROOT/'experiments'/tag).rglob('*') if p.is_file() and not p.name.endswith(('_probabilities.npz','_predictions.csv'))]
    dest=ROOT.parent/f'DineAssist_AI_{tag}_Report_Evidence.zip'
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in paths: z.write(p,p.relative_to(ROOT))
    print('Report evidence:',dest)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['smoke','verify','import-lab3','lab3','lab4','inference','evidence'])
    parser.add_argument('--archive',type=Path,help='Original Lab 3 full project ZIP')
    parser.add_argument('--query',default='Could you check if the garlic bread is available today?')
    parser.add_argument('--config',type=Path,help='Lab 4 experiment config, e.g. configs/lab4_v2.json')
    parser.add_argument('--fresh',action='store_true',help='Explicitly permit a new Lab 3 experiment (not original results).')
    a=parser.parse_args()
    if a.config:
        import os
        os.environ['DINEASSIST_LAB4_CONFIG']=str(a.config.resolve())
    if a.action=='smoke': run('tests/smoke.py')
    elif a.action=='verify': verify(ROOT)
    elif a.action=='import-lab3':
        if not a.archive: parser.error('--archive is required')
        import_original(a.archive.resolve())
    elif a.action=='lab3':
        if not a.fresh: parser.error('Use --fresh only for a NEW experiment; use import-lab3 for the reported run.')
        if any((ROOT/'data'/f'{s}.csv').exists() for s in SPLITS) or (ROOT/'saved_models/weights_manifest.json').exists():
            parser.error('Existing experiment detected. Use a clean extracted project for fresh training.')
        run('-m','src.data_pipeline');run('-m','src.baselines.train_baselines','--action','both');run('-m','src.report_results');verify(ROOT)
    elif a.action=='lab4':
        verify(ROOT);run('-m','src.architecture_diagram');run('-m','src.glove_vocab');run('-m','src.ablation_study','--action','all');run('src/inference.py',a.query);export_evidence()
    elif a.action=='inference': run('src/inference.py',a.query)
    elif a.action=='evidence': export_evidence()

if __name__=='__main__':
    try: main()
    except (ValueError,FileNotFoundError,KeyError) as e:
        print(f'ERROR: {e}',file=sys.stderr);sys.exit(1)
