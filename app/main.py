"""FastAPI backend: live intent prediction and benchmark data. Run with: uvicorn app.main:app --reload"""
import csv
import logging
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.predictors import MANIFEST, MODELS, ROOT, TAG, Registry, read_json

log = logging.getLogger('dineassist')

EXP = ROOT / 'experiments'
STATIC = Path(__file__).resolve().parent / 'static'
MAX_CHARS = 500
TABLES = {
    'master': f'{TAG}_master_comparison.csv',
    'ablation': f'{TAG}_ablation_table.csv',
    'custom_intent_recall': f'{TAG}_custom_intent_recall.csv',
    'failure_cases': f'{TAG}_failure_cases.csv',
}
if (EXP / f'{TAG}_challenge_results.csv').exists():
    TABLES['challenge'] = f'{TAG}_challenge_results.csv'
# Public plot name -> file. Only these names are served, so a request can never choose its own path.
PLOTS = {p.name: p for p in sorted((EXP / TAG / 'plots').glob('*.png'))}
PLOTS.update({f'lab3_{p.name}': p for p in sorted((EXP / 'plots').glob('*.png'))})
# Same three rows as the toy menu in src/demo.py: (name, price in PKR, stock)
DEMO_MENU = [('zinger burger', 450, 12), ('chicken pizza', 950, 0), ('cheese fries', 350, 8)]


# ---------- data read once at startup ----------

def parse(value):
    """CSV text -> number, boolean, None or text. float() keeps the stored value exactly."""
    if value == '':
        return None
    if value in ('True', 'False'):
        return value == 'True'
    try:
        return float(value) if re.search(r'[.eE]', value) else int(value)
    except ValueError:
        return value


def read_table(filename):
    with open(EXP / filename, encoding='utf-8', newline='') as f:
        return [{k: parse(v) for k, v in row.items()} for row in csv.DictReader(f)]


def open_demo_menu():
    db = sqlite3.connect(':memory:', check_same_thread=False)
    db.execute('CREATE TABLE menu (name TEXT PRIMARY KEY, price INTEGER, stock INTEGER)')
    db.executemany('INSERT INTO menu VALUES (?, ?, ?)', DEMO_MENU)
    return db


def list_models(registry, master):
    manifest = read_json(MANIFEST)
    metrics = {row['model']: row for row in master}
    result = []
    for model_id, (name, kind, manifest_key) in MODELS.items():
        row = metrics[name if kind == 'proposed' else model_id]
        entry = manifest[manifest_key]
        result.append(dict(
            id=model_id, name=name, kind=kind, available=model_id in registry.predictors,
            unavailable_reason=registry.errors.get(model_id),
            params_m=entry['parameter_count'] / 1e6, trainable_params_m=entry['trainable_parameter_count'] / 1e6,
            size_mb=entry['size_mb'], test_macro_f1=row['macro_f1'], test_accuracy=row['accuracy']))
    return result


@asynccontextmanager
async def lifespan(app):
    app.state.registry = Registry()
    app.state.tables = {key: read_table(filename) for key, filename in TABLES.items()}
    app.state.models = list_models(app.state.registry, app.state.tables['master'])
    app.state.menu = open_demo_menu()
    yield
    app.state.menu.close()


app = FastAPI(title='DineAssist AI', lifespan=lifespan)


# ---------- validation and errors ----------

class PredictRequest(BaseModel):
    text: str
    model: str = 'hybridnet'


class CompareRequest(BaseModel):
    text: str
    models: list[str]


def reject(message):
    raise HTTPException(status_code=422, detail=message)


def check_text(text):
    if not text.strip():
        reject('Please type a question first.')
    if len(text) > MAX_CHARS:
        reject(f'Your question has {len(text)} characters. Please keep it to {MAX_CHARS} or fewer.')
    if any('\ud800' <= c <= '\udfff' for c in text):  # half of a broken emoji; tokenizers cannot encode it
        reject('Your question contains a broken character. Please retype it.')
    if not any(c.isalpha() for c in text):
        reject('Please use words. Numbers, symbols and emoji alone cannot be understood.')


def check_model(model_id, registry):
    if model_id not in MODELS:
        reject('Unknown model. Choose one of: ' + ', '.join(MODELS) + '.')
    if model_id not in registry.predictors:
        reject(f'{MODELS[model_id][0]} is not available. {registry.errors[model_id]}')


@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, error: StarletteHTTPException):
    return JSONResponse({'detail': error.detail}, status_code=error.status_code)


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError):
    return JSONResponse({'detail': 'The request was not valid. Send your question as text and choose a model.'},
                        status_code=422)


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    log.error('Unexpected error on %s', request.url.path, exc_info=error)
    return JSONResponse({'detail': 'Something went wrong on the server. Please try again.'}, status_code=500)


# ---------- inference ----------

def menu_answer(db, text, intent):
    """Answer the two custom intents from the demo database; None for every other intent."""
    if intent not in ('check_item_availability', 'check_item_price'):
        return None
    rows = db.execute('SELECT name, price, stock FROM menu').fetchall()
    found = [row for row in rows if re.search(rf'\b{re.escape(row[0])}s?\b', text.lower())]
    if len(found) != 1:
        return 'Please name one item from the demo menu: ' + ', '.join(row[0].title() for row in rows) + '.'
    name, price, stock = found[0]
    if intent == 'check_item_price':
        return f'{name.title()} costs PKR {price}.'
    return f'{name.title()} is available — PKR {price}.' if stock > 0 else f'{name.title()} is currently out of stock.'


def run(state, model_id, text):
    result = state.registry.predict(model_id, text)
    result['response'] = None if result['low_confidence'] else menu_answer(state.menu, text, result['prediction'])
    return result


@app.get('/health')
def health(request: Request):
    return dict(status='ok', models_loaded=list(request.app.state.registry.predictors))


@app.get('/models')
def models(request: Request):
    return request.app.state.models


@app.post('/predict')
def predict(body: PredictRequest, request: Request):
    check_text(body.text)
    check_model(body.model, request.app.state.registry)
    return run(request.app.state, body.model, body.text)


@app.post('/compare')
def compare(body: CompareRequest, request: Request):
    check_text(body.text)
    if not body.models:
        reject('Choose at least one model to compare.')
    model_ids = list(dict.fromkeys(body.models))  # drop repeats, keep order
    for model_id in model_ids:
        check_model(model_id, request.app.state.registry)
    return [run(request.app.state, model_id, body.text) for model_id in model_ids]


# ---------- benchmarks and pages ----------

@app.get('/benchmarks')
def benchmarks(request: Request):
    return dict(request.app.state.tables, plots=[f'/plots/{name}' for name in PLOTS])


@app.get('/plots/{name}')
def plot(name: str):
    if name not in PLOTS:
        raise HTTPException(status_code=404, detail='Plot not found.')
    return FileResponse(PLOTS[name], media_type='image/png')


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(STATIC / 'index.html')


app.mount('/static', StaticFiles(directory=STATIC), name='static')
