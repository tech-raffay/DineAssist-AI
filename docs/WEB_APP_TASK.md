# Task: build the DineAssist AI web application (terminal project)

Paste this into your coding assistant after cloning the repo. Read `docs/PROJECT_CONTEXT.md` first.

## Goal

A FastAPI backend + plain HTML/CSS/JS frontend in `app/` that serves live intent predictions from the saved models and meets every mandatory feature in section 7 of `docs/PROJECT_CONTEXT.md`. It must run on a Windows laptop on CPU.

## Hard rules

- `app/` contains no training code and never reads `data/*.csv`. Import `src/inference.py` for HybridNet.
- Load every model once at startup (FastAPI lifespan), not per request.
- Do not modify `configs/config.yaml`, anything in `data/`, `saved_models/`, or `experiments/` (checksums depend on them).
- Never invent metrics: the benchmarks tab reads the existing CSV/JSON/PNG files.
- If DistilBERT/RoBERTa weights are missing, the app still starts and lists them as unavailable.

## Files to create

```
app/__init__.py
app/predictors.py      BaselinePredictor (see PROJECT_CONTEXT section 6) + a registry wrapping ModelPredictor
app/main.py            FastAPI app, lifespan loading, routes, error handlers, static files
app/static/index.html  two tabs: "Live Inference" and "Benchmarks"
app/static/app.js
app/static/style.css
tests/test_app.py      pytest with fastapi TestClient
```

Add `fastapi`, `uvicorn[standard]`, `pytest`, `httpx` to `requirements.txt`. Run with `uvicorn app.main:app --reload`.

## API

- `GET /health` → `{status, models_loaded}`
- `GET /models` → list of `{id, name, kind: "proposed"|"baseline", available, params_m, size_mb, test_macro_f1, test_accuracy}` (values from `experiments/lab4_master_comparison.csv` and `weights_manifest.json`)
- `POST /predict` body `{text, model}` (model id: `hybridnet`, `textcnn`, `bilstm`, `distilbert`, `roberta`) → `{model, prediction, confidence, latency_ms, low_confidence, top3:[{intent, probability}], explanation:{tokens:[{token, score, in_vocabulary}]}, response?}`
- `POST /compare` body `{text, models:[...]}` → list of the above for the same text
- `GET /benchmarks` → master table, ablation table, custom-intent recall table, failure cases (from `experiments/`), list of plot URLs
- `GET /plots/{name}` → serve only whitelisted PNGs from `experiments/lab4/plots/` and `experiments/plots/`

## Explanation

- HybridNet: use `explanation.tokens` from `ModelPredictor.predict` (`probability_drop`).
- TextCNN/BiLSTM: same token occlusion (replace each token id with 1 = `<UNK>`, measure drop in predicted-class probability).
- Transformers: occlusion over word-piece tokens with the tokenizer's unk/mask token, or return no explanation with a note.

## UI

- Live tab: text box, example query chips (e.g. "Is zinger burger available right now?", "How much is cheese fries?", "Where is my order?", "I want to canvel my order", "if I purchase veggie pizza what will it set me back"), model dropdown, "Compare with baseline" toggle that shows HybridNet and the chosen baseline side by side.
- Each result card: intent, confidence bar (%), latency ms, top-3, warning badge when confidence < 0.60 ("Low confidence — please rephrase"), tokens highlighted by importance (colour intensity = score; negative scores in another colour; out-of-vocabulary tokens underlined).
- Optional: for `check_item_availability` / `check_item_price`, answer from a toy SQLite menu like `src/demo.py` ("Zinger Burger is available — PKR 450"). Label it as a demo database.
- Benchmarks tab: master comparison table (HybridNet row highlighted), ablation table, custom-intent recall table, failure cases table, images: architecture.png, ablation_delta.png, tradeoff.png, full_confusion.png, roc_curves.png, pr_curves.png, xai_1..3.png.

## Validation (feature 5)

Reject with HTTP 422 and a friendly message: empty or whitespace-only text; more than 500 characters; text with no letters; unknown model id; model not available. Add global exception handlers so no traceback ever reaches the UI. The UI shows these messages in an alert box.

## Tests (`tests/test_app.py`)

Health, models list, prediction for each available model, compare, empty text, 501-character text, emoji-only text, unknown model, benchmarks endpoint, plot whitelist (path traversal like `../configs/config.yaml` must fail).

## After it works

1. README: add a system architecture diagram (browser → FastAPI → predictors → saved_models), run steps, the benchmark table, and UI screenshots in `docs/screenshots/`.
2. Commits split between the two members (each from their own account), e.g. Awais: `app/predictors.py` + tests; Raffay: `app/main.py` + frontend.
3. Tag and publish release `v3.0-terminal`.
