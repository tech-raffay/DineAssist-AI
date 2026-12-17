# Customer Support System (DineAssist AI)

AIC380 – Artificial Neural Networks & Deep Learning | COMSATS University Islamabad, Attock Campus

DineAssist AI classifies restaurant customer queries (for example *"Is Zinger Burger available right now?"*) into one of 32 intents, so a backend can fetch the matching business data. It is a semester project in three stages:

| Stage | Content | Release |
|---|---|---|
| Lab 3 | Data pipeline + 4 baseline models (TextCNN, BiLSTM, DistilBERT, RoBERTa) | `v1.0-lab3` |
| Lab 4 | Custom HybridNet, ablation study, standalone inference | `v2.0-lab4` |
| Terminal | Web interface with live inference | `v3.0-terminal` |

## Repository structure

```
configs/config.yaml               experiment settings (seed 42, max length 48, epochs, learning rates)
src/data_pipeline.py              download, clean, split 70/15/15, vocabulary from training data only
src/baselines/models.py           TextCNN, BiLSTM, DistilBERT, RoBERTa definitions
src/baselines/train_baselines.py  training, best-checkpoint saving, reload and test evaluation
src/metrics.py                    shared metrics: accuracy, precision, recall, F1, ROC-AUC, PR-AUC, latency
src/report_results.py             tables, learning curves, confusion matrices, ROC/PR curves, gap analysis
src/demo.py                       reload best model and answer queries against a toy SQLite menu
src/glove_vocab.py                Lab 4: vocabulary from training data + GloVe 6B (100d), frozen embedding table
src/proposed_model.py             Lab 4: DineAssist HybridNet and its ablation variants
src/train_proposed.py             Lab 4: training, best-checkpoint saving, reload and test evaluation
src/ablation_study.py             Lab 4: baseline re-evaluation, ablations, master table, plots, error audit, XAI
src/inference.py                  Lab 4: ModelPredictor, loads saved weights only (no training, no dataset)
app/main.py                       Terminal: FastAPI routes, validation, error handlers
app/predictors.py                 Terminal: loads every saved model once, predicts, explains
app/static/                       Terminal: HTML, CSS and JavaScript frontend
tests/test_app.py                 web application tests
tests/smoke.py                    CPU check of every variant and the inference contract
run_project.py                    one entry point for the whole pipeline
scripts/download_weights.py       fetch the large transformer checkpoints from the GitHub release
notebooks/colab_lab3_runner.ipynb Lab 3 on a Colab GPU
notebooks/colab_lab4_runner.ipynb Lab 4 on a Colab GPU (same Drive folder)
data/                             locked train / val / test / train_used splits (generated)
saved_models/                     checkpoints, preprocessors, weights_manifest.json (generated)
experiments/                      metrics, predictions and plots (generated)
```

## Running Lab 3

**Recommended: Google Colab (T4 GPU).** Open `notebooks/colab_lab3_runner.ipynb` in Colab, set your repository URL in step 2, and run the steps in order. A full run takes about 30–45 minutes.

**Local:**

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch
pip install -r requirements.txt
python run_project.py lab3 --fresh # full experiment
python run_project.py verify       # check split hashes and checkpoints
```

## Lab 4: DineAssist HybridNet

The Lab 3 gap analysis showed that the lightweight baselines fail on the two project-specific intents: on the test set BiLSTM recalls only 2.5% of `check_item_availability` and `check_item_price` queries, and TextCNN 15% of price queries. The test queries use words that never occur in the 6,400 training samples ("purchase", "served", "set me back"), which the training-only vocabulary maps to `<UNK>`. Only RoBERTa (499 MB) handles them.

HybridNet combines four components, each removed in one ablation variant:

| Component | Purpose | Ablation variant |
|---|---|---|
| Frozen GloVe 6B 100d embeddings (~50k words) | meaning for words unseen in training | `without_glove` (Lab 3 vocabulary, trainable embeddings) |
| Multi-scale CNN (kernels 3/5/7, 64 filters each) | local phrases such as "in stock" | `without_cnn` |
| Masked additive attention | weight the informative tokens | `without_attention` (masked mean pooling) |
| Focal loss (γ = 2) | focus training on hard examples | `without_focal` (cross-entropy) |

All variants use the locked Lab 3 split, seed 42, AdamW (lr 0.001), batch 32, up to 8 epochs with patience 2, and checkpoint selection by validation macro-F1. The GloVe vocabulary is built from training data and GloVe only. Lab 3 used a 4-epoch budget.

Run on Colab with `notebooks/colab_lab4_runner.ipynb`, or locally:

```bash
python tests/smoke.py
python run_project.py lab4
python src/inference.py "Is zinger burger available today?"
```

## Web application

A FastAPI backend with an HTML/CSS/JavaScript frontend. It runs on a laptop CPU, loads the saved weights once at startup, and contains no training code and no dataset access.

```mermaid
flowchart LR
    B["Browser<br/>app/static"] -->|"/predict, /compare"| M["FastAPI<br/>app/main.py"]
    B -->|"/models, /benchmarks, /plots"| M
    M --> R["Model registry<br/>app/predictors.py"]
    R --> H["HybridNet<br/>src/inference.py"]
    R --> L["TextCNN, BiLSTM, DistilBERT, RoBERTa<br/>src/baselines/models.py"]
    H --> S[("saved_models/")]
    L --> S
    M --> E[("experiments/<br/>stored tables and plots")]
    M --> D[("Demo menu<br/>in-memory SQLite")]
```

### Run it (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch
pip install -r requirements.txt
python scripts/download_weights.py --repo tech-raffay/DineAssist-AI --tag v1.0-lab3   # optional: DistilBERT and RoBERTa
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. If that port is busy, add `--port 8010`. Without the optional download, the app still starts and lists the two transformers as unavailable.

Run the tests with `python -m pytest tests/test_app.py`.

### Features

- Live intent prediction with confidence, latency, top 3 intents and a warning below 60% confidence.
- HybridNet side by side with any baseline on the same question.
- Word highlights from token occlusion: each word is hidden once and the probability drop is measured.
- A Benchmarks tab that reads the stored files in `experiments/`.
- Clear messages for empty, too long (over 500 characters) or letterless input.

| Route | Purpose |
|---|---|
| `GET /health` | status and loaded models |
| `GET /models` | all five models with stored size and test scores |
| `POST /predict` | one prediction: `{text, model}` |
| `POST /compare` | the same text through several models: `{text, models}` |
| `GET /benchmarks` | stored result tables and plot URLs |
| `GET /plots/{name}` | stored plots, by whitelisted name only |

### Screenshots

![Live prediction](docs/screenshots/live.png)
![HybridNet compared with a baseline](docs/screenshots/compare.png)
![Low-confidence warning](docs/screenshots/low_confidence.png)
![Validation message](docs/screenshots/validation.png)
![Benchmarks tab](docs/screenshots/benchmarks.png)

### Benchmark

Test set of 4,427 queries, Tesla T4, from `experiments/lab4_master_comparison.csv`. Latency on a laptop CPU is different.

| Model | Accuracy | Macro-F1 | Parameters | Latency | Size |
|---|---|---|---|---|---|
| TextCNN | 97.27% | 94.77% | 0.41 M | 0.96 ms | 1.6 MB |
| BiLSTM | 96.57% | 91.89% | 0.39 M | 0.97 ms | 1.6 MB |
| DistilBERT | 99.30% | 98.10% | 66.98 M | 3.84 ms | 267.9 MB |
| RoBERTa | 99.73% | 99.71% | 124.67 M | 8.00 ms | 498.7 MB |
| **HybridNet** | 97.11% | 94.95% | 5.45 M (0.33 M trainable) | 2.34 ms | 21.8 MB |

HybridNet beats both lightweight baselines on macro-F1, but not the transformers, and its accuracy is slightly below TextCNN. Its main weakness is price questions with unusual wording, which it often labels as availability (25% recall on `check_item_price`).

## Using the trained checkpoints

TextCNN and BiLSTM weights are committed in `saved_models/baselines/`. DistilBERT (~268 MB) and RoBERTa (~499 MB) are too large for Git and are attached to the `v1.0-lab3` release. Download and verify them with:

```bash
python scripts/download_weights.py --repo tech-raffay/DineAssist-AI --tag v1.0-lab3
python run_project.py verify
python -m src.demo --query "Is zinger burger available right now?"
```

## Notes

- The test set is used only for final evaluation. Checkpoints are selected by validation macro-F1.
- Latency is the model forward pass for one sample, not the full end-to-end response time.
- The dataset is hybrid synthetic, so high scores here do not prove real-world performance.
- `src/demo.py` uses a toy SQLite menu; it is not a live restaurant system.

## Data source and licence

GloVe: J. Pennington, R. Socher and C. D. Manning (2014), *GloVe: Global Vectors for Word Representation*, PDDL licence, https://nlp.stanford.edu/projects/glove/ (downloaded from https://huggingface.co/stanfordnlp/glove).

Bitext Innovations (2024), *Restaurants LLM Chatbot Training Dataset*, CDLA-Sharing-1.0: https://huggingface.co/datasets/bitext/Bitext-restaurants-llm-chatbot-training-dataset. Two extra intents (`check_item_availability`, `check_item_price`) were added from synthetic templates, with separate template families in each split. Pretrained models: `distilbert/distilbert-base-uncased` and `FacebookAI/roberta-base` from Hugging Face.

## Team

| Registration No. | Name |
|---|---|
| FA23-BCS-051 | M. Awais |
| FA23-BCS-23 | M. Raffay |
