# DineAssist AI — complete project context (handoff)

Last updated: 2026-12-17. Read this whole file before changing anything.

## 1. Course, team, deliverables

- Course: AIC380 Artificial Neural Networks & Deep Learning, COMSATS University Islamabad, Attock Campus. Instructor: Maryam Bibi.
- Team (2 members; a third member, Rizwan, left the project and must not appear anywhere):
  - M. Awais — FA23-BCS-051 — GitHub `Mawais-10`
  - M. Raffay — FA23-BCS-23 — GitHub `tech-raffay` (repo owner)
- Repository: https://github.com/tech-raffay/DineAssist-AI (public, branch `main`)
- Releases: `v1.0-lab3` (has DistilBERT + RoBERTa weights attached), `v2.0-lab4` (no assets). Next: `v3.0-terminal`.
- Project title in all documents: **Customer Support System (DineAssist AI)**.

| Stage | Statement | Status |
|---|---|---|
| Lab 3 — data pipeline + 4 baselines | done | report written, release `v1.0-lab3` |
| Lab 4 — custom model, ablation, comparison, inference | done | report written, release `v2.0-lab4` |
| Terminal project — web app + final report + viva (30% of lab terminal) | **NOT STARTED** | this is the next job |

Individual grading: marks are scaled by each member's own Git commits and viva answers. So far every commit is authored by M. Raffay. Awais must commit part of the terminal project himself, from his own account, and be able to explain it. Never fake commit authorship.

## 2. The problem

Restaurant customers ask questions ("Is Zinger Burger available right now?") instead of phoning the restaurant. The deep learning model classifies the query into one of **32 intents**. A backend then answers from the restaurant database (the model never memorises stock or prices).

Input tensor `(B, 48)` token IDs + mask → output logits `(B, 32)`.

The 32 intents (id: name): 0 apply_franchise, 1 cancel_catering, 2 cancel_order, 3 cancel_reservation, 4 change_catering, 5 change_order, 6 change_reservation, 7 check_item_availability, 8 check_item_price, 9 check_menu, 10 check_offers, 11 customer_service, 12 delivery_time, 13 events, 14 file_complaint, 15 find_franchise, 16 find_restaurant, 17 franchising, 18 human_agent, 19 information_allergens, 20 information_catering, 21 information_company, 22 leave_review, 23 locations, 24 make_reservation, 25 order_catering, 26 order_food_online, 27 order_issue, 28 payment_methods, 29 privacy_policy, 30 report_payment_issue, 31 track_order.

`check_item_availability` and `check_item_price` are the two **custom intents** added for this project (synthetic templates); they are the most important ones.

## 3. Data (locked; never change)

- Bitext Restaurants LLM Chatbot Training Dataset (Hugging Face, CDLA-Sharing-1.0): 30,000 queries, 30 intents → 28,980 after cleaning + 560 custom synthetic queries = **29,540 queries, 32 intents**.
- Split (stratified 70/15/15, seed 42): train pool 20,686 · **train_used 6,400 (200 per intent)** · validation 4,427 · test 4,427. Custom intents: 40 test queries each, written with templates never used in training.
- Files: `data/{train,val,test,train_used}.csv`; hashes in `saved_models/preprocessors/split_hashes.json`. Exact normalised overlap between splits = 0.

## 4. Lab 3 results (Tesla T4, test set)

| Model | Accuracy | Macro-F1 | Params | Latency* | Size |
|---|---|---|---|---|---|
| TextCNN | 97.27% | 94.77% | 0.41 M | 1.48 ms | 1.63 MB |
| BiLSTM | 96.57% | 91.89% | 0.39 M | 1.33 ms | 1.58 MB |
| DistilBERT | 99.30% | 98.10% | 66.98 M | 4.08 ms | 267.9 MB |
| RoBERTa | 99.73% | 99.71% | 124.67 M | 9.08 ms | 498.7 MB |

*Lab 3 run latency; Lab 4 re-measured them (table in section 5).

Training: AdamW, cross-entropy, batch 32, ≤4 epochs, patience 2, best checkpoint by validation macro-F1, lr 0.001 (CNN/LSTM) and 3e-5 (transformers).

**Gap found:** small models fail on the custom intents (test recall: BiLSTM 2.5% / 2.5%, TextCNN 65% availability / 15% price, DistilBERT 100% / 50%, RoBERTa 100% / 100%) because test words like "purchase", "served", "set me back" are not in the 6,400-sample training vocabulary.

## 5. Lab 4 — DineAssist HybridNet

Architecture: token IDs (B,48) → **frozen GloVe 6B 100d embedding** (vocab 51,259 = training tokens + top 50k GloVe words) (B,48,100) → in parallel **multi-scale CNN** (kernels 3/5/7 × 64) (B,48,192) and **BiLSTM** 96/direction (B,48,192) → concat + LayerNorm (B,48,384) → **masked additive attention** pooling (B,384) → Dense 128 + ReLU + dropout 0.3 → Linear (B,32). Trained with **focal loss γ=2**, AdamW lr 0.001, ≤8 epochs, patience 2. Params 5.45 M total, **0.33 M trainable**. Training tokens missing from GloVe (1,118, mostly typos) have fixed random vectors.

Master comparison (same test set, same T4, same `src/metrics.py`):

| Model | Accuracy | Macro-F1 | Params (M) | Latency | Size |
|---|---|---|---|---|---|
| TextCNN | 97.27% | 94.77% | 0.41 | 0.96 ms | 1.6 MB |
| BiLSTM | 96.57% | 91.89% | 0.39 | 0.97 ms | 1.6 MB |
| DistilBERT | 99.30% | 98.10% | 66.98 | 3.84 ms | 267.9 MB |
| RoBERTa | 99.73% | 99.71% | 124.67 | 8.00 ms | 498.7 MB |
| **HybridNet** | 97.11% | 94.95% | 5.45 (0.33 trainable) | 2.34 ms | 21.8 MB |

Ablation (Δ = variant − full, macro-F1 percentage points):

| Variant | Macro-F1 | Δ | Val macro-F1 | Availability recall | Price recall |
|---|---|---|---|---|---|
| A full | 94.95% | — | 97.50% | 87.5% | 25% |
| B without attention | 97.23% | +2.28 | 98.00% | 100% | 70% |
| C without CNN | 96.64% | +1.69 | 97.98% | 95% | 60% |
| D without focal | 95.02% | +0.07 | 97.79% | 100% | 10% |
| E without GloVe | 92.34% | **−2.61** | 95.31% | 15% | 42.5% |

Conclusions (state honestly, never exaggerate): GloVe is the component that closes the Lab 3 gap. Attention and CNN did not help on these short queries (median 12 tokens). Focal loss had no clear effect. HybridNet beats both lightweight baselines on macro-F1 but not the transformers, and its accuracy is slightly below TextCNN. One seed only. Main error: price queries "if I purchase X what will it set me back" → predicted availability (30 of 128 errors); occlusion shows the food item name drives the prediction (shortcut). Other errors: misspelled key words ("canvel", "mnu", "omdify").

## 6. Repository map

```
configs/config.yaml            Lab 3 settings (seed 42, max_length 48, ...). Do not edit: checksums depend on it.
configs/lab4.json              Lab 4 training + GloVe settings
src/data_pipeline.py           dataset download/cleaning/splitting; config(), sha(), tokens(), verify_splits()
src/baselines/models.py        TextCNN, BiLSTM, TransformerClassifier, build(), encode()
src/baselines/train_baselines.py  training, reload_model(), benchmark()
src/metrics.py                 evaluate(), scores(), latency()
src/report_results.py          Lab 3 plots + gap_analysis.md
src/demo.py                    toy SQLite menu demo (zinger burger 450 PKR stock 12; chicken pizza 950 stock 0; cheese fries 350 stock 8)
src/glove_vocab.py             builds saved_models/preprocessors/lab4_vocab.json + lab4_glove_init.safetensors
src/proposed_model.py          HybridNet, VARIANTS, tokenize(), encode(), make_model()
src/train_proposed.py          trains a variant, saves checkpoint, evaluates
src/ablation_study.py          re-benchmarks baselines, trains variants, tables, plots, failure cases, XAI
src/inference.py               ModelPredictor (HybridNet) — loads saved weights only
tests/smoke.py                 CPU smoke test
run_project.py                 entry point: smoke | verify | lab3 --fresh | lab4 | inference | evidence
scripts/download_weights.py    downloads DistilBERT/RoBERTa from release v1.0-lab3 and checks SHA-256
notebooks/colab_lab3_runner.ipynb, colab_lab4_runner.ipynb   executed Colab runs (evidence)
saved_models/baselines/        textcnn_best.safetensors, bilstm_best.safetensors (+ distilbert/roberta after download; git-ignored)
saved_models/proposed/best_model.safetensors   HybridNet (full)
saved_models/ablations/        full, without_attention, without_cnn, without_focal, without_glove (.safetensors)
saved_models/preprocessors/    vocab.json (Lab 3, 1,671 tokens), lab4_vocab.json (51,259), class_map.json,
                               lab4_model.json (deployment meta), distilbert/, roberta/ (tokenizer + config)
saved_models/weights_manifest.json   every checkpoint: params, size, sha256, best epoch, val macro-F1
experiments/                   Lab 3: lab3_baselines_table.csv, *_metrics.json, *_predictions.csv, plots/
experiments/lab4_master_comparison.csv, lab4_ablation_table.csv, lab4_custom_intent_recall.csv, lab4_failure_cases.csv
experiments/lab4/              per-model metrics/predictions/confusion + plots/ (architecture.png, ablation_delta.png,
                               tradeoff.png, validation_curves.png, roc_curves.png, pr_curves.png, *_confusion.png, xai_1..3.png)
```

### How to load models without training code or dataset access

- HybridNet: `from src.inference import ModelPredictor; p = ModelPredictor(); p.predict("text")` → `{prediction, confidence, latency_ms, explanation:{method, tokens:[{token, in_vocabulary, probability_drop, attention_weight}]}}`. Checks checksums from `lab4_model.json`.
- Baselines: **do NOT use `reload_model()`** from `train_baselines.py` — it calls `verify_splits()`, which reads the dataset CSVs (forbidden at inference). Instead:
  ```python
  import json, yaml
  from safetensors.torch import load_file
  from src.baselines.models import build, encode
  ROOT = Path(...); PRE = ROOT/'saved_models/preprocessors'
  c = yaml.safe_load((ROOT/'configs/config.yaml').read_text())
  vocab = json.loads((PRE/'vocab.json').read_text()); labels = json.loads((PRE/'class_map.json').read_text())
  model, tok = build(name, c, vocab, labels, PRE/name, pretrained=False)   # tok is None for textcnn/bilstm
  model.load_state_dict(load_file(str(ROOT/f'saved_models/baselines/{name}_best.safetensors')), strict=True); model.eval()
  ids, mask = encode([text], c, vocab, tok); logits = model(ids, mask)
  ```
  Verify each file against `weights_manifest.json[name]['sha256']`.
- `src/baselines/models.py` imports `transformers` even for TextCNN/BiLSTM, so `transformers==4.57.3` must be installed.
- DistilBERT/RoBERTa weights are not in Git: `python scripts/download_weights.py --repo tech-raffay/DineAssist-AI --tag v1.0-lab3`. RoBERTa needs ~0.5 GB RAM; make transformers optional (load only if the file exists).

### Local setup (Windows)

```powershell
git clone https://github.com/tech-raffay/DineAssist-AI.git
cd DineAssist-AI
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch
pip install -r requirements.txt
python tests/smoke.py
python src/inference.py "Is zinger burger available today?"
```

## 7. Terminal project requirements (from the official statement)

Approved stacks: **Track A (recommended)** FastAPI/Flask backend with `/predict`, `/models`, `/benchmarks` + HTML/CSS/JS or React frontend; or Track B Streamlit/Gradio. The app must import `src/inference.py`, load stored weights from `saved_models/` **once at startup**, and contain **zero training code inside `app/`**.

Mandatory features:
1. Real-time raw text input → inference with the stored proposed model.
2. Model switcher: run the same input through HybridNet and at least one Lab 3 baseline, compare predictions and latency live.
3. Predicted class, probability/confidence bar, latency (ms), clear **low-confidence warning**, live explanation (highlighted tokens) next to every prediction.
4. Analytics/Benchmarks tab: 4 baselines vs proposed table, ablation chart, confusion matrix/ROC curves, parameter specs.
5. Graceful validation: empty/invalid input → clear UI message, never a Python traceback.

Module 8: release `v3.0-terminal`; complete repo (configs/, src/, saved_models/, experiments/, app/); verified requirements.txt; weights_manifest.json; portfolio-quality README with system architecture diagram, setup steps, benchmark table, UI screenshots. Final technical report 4–6 pages (IEEE/structured): problem, 2024–26 literature, data pipeline, 4 baselines, proposed architecture + tensor diagram, ablation, comparison, error analysis, web architecture, limitations.

Viva (12–15 min): live demo; examiner gives unseen/tricky/adversarial inputs and toggles baseline vs proposed; random member locates model blocks, loss function, preprocessing parity and weight loading in `src/`; each member answers 2 questions (backprop, CNN/RNN/attention, metrics, ablations) + Git commit review.

Rubric: web integration & live inference 25% · proposed model & benchmark 25% · ablation & error analysis 15% · code & report 10% · individual viva 25%.

## 8. Existing reports

Lab 3 and Lab 4 reports were written in Claude Docs (owner's claude.ai account) and are exported to PDF from there. Their numbers are the ones in sections 4–5 above.
