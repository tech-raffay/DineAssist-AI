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
run_project.py                    one entry point for the whole pipeline
scripts/download_weights.py       fetch the large transformer checkpoints from the GitHub release
notebooks/colab_lab3_runner.ipynb run everything on a Colab GPU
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

Bitext Innovations (2024), *Restaurants LLM Chatbot Training Dataset*, CDLA-Sharing-1.0: https://huggingface.co/datasets/bitext/Bitext-restaurants-llm-chatbot-training-dataset. Two extra intents (`check_item_availability`, `check_item_price`) were added from synthetic templates, with separate template families in each split. Pretrained models: `distilbert/distilbert-base-uncased` and `FacebookAI/roberta-base` from Hugging Face.

## Team

| Registration No. | Name |
|---|---|
| FA23-BCS-051 | M. Awais |
| FA23-BCS-23 | M. Raffay |
