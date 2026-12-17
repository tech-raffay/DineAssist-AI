"""Web app tests. Run from the project root with: python -m pytest tests/test_app.py"""
import csv
import json
import re
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import main, predictors  # noqa: E402
from app.predictors import TAG, HYBRID_NAME  # noqa: E402

MODEL_IDS = ['hybridnet', 'textcnn', 'bilstm', 'distilbert', 'roberta']
QUERY = 'Is zinger burger available right now?'


@pytest.fixture(scope='module')
def client():
    with TestClient(main.app, raise_server_exceptions=False) as c:
        yield c


def skip_if_unavailable(client, model_id):
    if model_id not in client.get('/health').json()['models_loaded']:
        pytest.skip(f'{model_id} weights are not downloaded')


def assert_friendly(response, status=422):
    assert response.status_code == status
    message = response.json()['detail']
    assert isinstance(message, str) and message and 'Traceback' not in message
    return message


def check_result(result, model_id):
    assert result['model'] == model_id
    assert 0 < result['confidence'] <= 1 and result['latency_ms'] > 0
    assert result['low_confidence'] == (result['confidence'] < 0.60)
    assert len(result['top3']) == 3
    assert result['top3'][0]['intent'] == result['prediction']
    assert result['top3'][0]['probability'] == pytest.approx(result['confidence'], abs=1e-5)
    assert result['explanation']['tokens']
    assert all(set(t) == {'token', 'score', 'in_vocabulary'} for t in result['explanation']['tokens'])


def test_health(client):
    body = client.get('/health').json()
    assert body['status'] == 'ok'
    assert {'hybridnet', 'textcnn', 'bilstm'} <= set(body['models_loaded'])


def test_models_list_matches_stored_results(client):
    listed = client.get('/models').json()
    assert [m['id'] for m in listed] == MODEL_IDS
    assert [m['kind'] for m in listed] == ['proposed'] + ['baseline'] * 4
    with open(ROOT / f'experiments/{TAG}_master_comparison.csv', encoding='utf-8') as f:
        stored = {row['model']: row for row in csv.DictReader(f)}
    for m in listed:
        row = stored[HYBRID_NAME if m['id'] == 'hybridnet' else m['id']]
        assert m['test_accuracy'] == float(row['accuracy'])
        assert m['test_macro_f1'] == float(row['macro_f1'])
        assert m['params_m'] == pytest.approx(float(row['parameters_m']))
        assert m['size_mb'] == float(row['size_mb'])


@pytest.mark.parametrize('model_id', MODEL_IDS)
def test_predict(client, model_id):
    skip_if_unavailable(client, model_id)
    result = client.post('/predict', json={'text': QUERY, 'model': model_id}).json()
    check_result(result, model_id)
    assert result['prediction'] == 'check_item_availability'
    assert result['response'] == 'Zinger Burger is available — PKR 450.'


@pytest.mark.parametrize('model_id', MODEL_IDS)
def test_live_predictions_match_stored_predictions(client, model_id):
    """Preprocessing parity: the app must reproduce the evaluation run."""
    skip_if_unavailable(client, model_id)
    file = 'full' if model_id == 'hybridnet' else model_id
    with open(ROOT / f'experiments/{TAG}/{file}_predictions.csv', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))[::443]
    for row in rows:
        result = client.post('/predict', json={'text': row['text'], 'model': model_id}).json()
        assert result['prediction'] == row['prediction']
        assert result['confidence'] == pytest.approx(float(row['confidence']), abs=1e-4)


def test_compare(client):
    results = client.post('/compare', json={'text': QUERY, 'models': ['hybridnet', 'textcnn']}).json()
    assert len(results) == 2
    for result, model_id in zip(results, ['hybridnet', 'textcnn']):
        check_result(result, model_id)


def test_low_confidence_and_unknown_words(client):
    result = client.post('/predict', json={'text': 'asdfgh qwrtzx', 'model': 'hybridnet'}).json()
    assert result['low_confidence'] and result['response'] is None
    assert not any(t['in_vocabulary'] for t in result['explanation']['tokens'])
    assert result['notes']


@pytest.mark.parametrize('text', ['', '   \n\t ', 'a' * 501, '🍔🍕🔥', '12345 !!!'])
def test_bad_text_is_rejected(client, text):
    assert_friendly(client.post('/predict', json={'text': text, 'model': 'hybridnet'}))
    assert_friendly(client.post('/compare', json={'text': text, 'models': ['hybridnet', 'textcnn']}))


def test_500_characters_are_accepted(client):
    text = ('is zinger burger available ' * 30)[:500]
    result = client.post('/predict', json={'text': text, 'model': 'hybridnet'}).json()
    assert len(result['explanation']['tokens']) == 48


def test_bad_model_is_rejected(client):
    assert 'Unknown model' in assert_friendly(client.post('/predict', json={'text': QUERY, 'model': 'gpt'}))
    assert_friendly(client.post('/compare', json={'text': QUERY, 'models': ['hybridnet', 'gpt']}))
    assert_friendly(client.post('/compare', json={'text': QUERY, 'models': []}))


@pytest.mark.parametrize('body', [b'not json', b'{}', b'{"text": 5}', b'{"text": null}', b'{"text": "\\ud800 hi"}'])
def test_malformed_body_is_rejected(client, body):
    assert_friendly(client.post('/predict', content=body, headers={'Content-Type': 'application/json'}))


def test_unexpected_error_hides_traceback(client, monkeypatch):
    def broken(*args):
        raise RuntimeError('secret detail')
    monkeypatch.setattr(main, 'run', broken)
    message = assert_friendly(client.post('/predict', json={'text': QUERY}), status=500)
    assert 'secret' not in message


def test_missing_weights_are_listed_as_unavailable(client, monkeypatch, tmp_path):
    manifest = json.loads(predictors.MANIFEST.read_text(encoding='utf-8'))
    for name in ('distilbert', 'roberta'):
        manifest[name]['filename'] = 'saved_models/baselines/missing.safetensors'
    fake = tmp_path / 'manifest.json'
    fake.write_text(json.dumps(manifest), encoding='utf-8')
    monkeypatch.setattr(predictors, 'MANIFEST', fake)
    registry = predictors.Registry()
    assert set(registry.predictors) == {'hybridnet', 'textcnn', 'bilstm'}
    assert set(registry.errors) == {'distilbert', 'roberta'}
    monkeypatch.setattr(main.app.state, 'registry', registry)
    assert 'not available' in assert_friendly(client.post('/predict', json={'text': QUERY, 'model': 'roberta'}))


def test_benchmarks(client):
    body = client.get('/benchmarks').json()
    expected = {k: list(csv.DictReader(open(ROOT / f'experiments/{TAG}_{f}.csv', encoding='utf-8')))
                for k, f in (('master', 'master_comparison'), ('ablation', 'ablation_table'), ('custom_intent_recall', 'custom_intent_recall'))}
    assert [len(body[k]) for k in expected] == [len(v) for v in expected.values()]
    assert body['failure_cases']
    assert body['ablation'][0]['macro_f1'] == float(expected['ablation'][0]['macro_f1'])
    for url in body['plots']:
        response = client.get(url)
        assert response.status_code == 200 and response.headers['content-type'] == 'image/png'


@pytest.mark.parametrize('name', ['../configs/config.yaml', '..%2Fconfigs%2Fconfig.yaml', '%2e%2e%2f%2e%2e%2fconfigs%2fconfig.yaml',
                                  '..%5Cconfigs%5Cconfig.yaml', 'config.yaml', 'unknown.png'])
def test_plot_whitelist(client, name):
    assert_friendly(client.get(f'/plots/{name}'), status=404)


def test_app_has_no_training_code_or_dataset_access():
    source = '\n'.join(p.read_text(encoding='utf-8') for p in (ROOT / 'app').glob('*.py'))
    assert not re.search(r'train_baselines|train_proposed|reload_model|verify_splits|\.backward\(|optim|data/|read_csv', source)
    assert 'src.baselines.train_baselines' not in sys.modules
