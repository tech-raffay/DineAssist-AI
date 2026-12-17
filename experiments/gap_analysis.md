# Empirical gap analysis — Lab 3

Validation-selected baseline: **roberta** (validation macro F1 0.9965; held-out test macro F1 0.9971).
Fastest measured model: **bilstm**, 1.33 ms/sample on Tesla T4.

## Observed weaknesses
- textcnn: weakest recall check_item_price (0.150); largest off-diagonal normalized confusion check_item_price → track_order (0.450); best-epoch train–validation accuracy gap +0.010; latency 1.48 ms.
- bilstm: weakest recall check_item_availability (0.025); largest off-diagonal normalized confusion check_item_availability → check_offers (0.500); best-epoch train–validation accuracy gap +0.015; latency 1.33 ms.
- distilbert: weakest recall check_item_price (0.500); largest off-diagonal normalized confusion check_item_price → check_item_availability (0.500); best-epoch train–validation accuracy gap +0.003; latency 4.08 ms.
- roberta: weakest recall check_menu (0.980); largest off-diagonal normalized confusion apply_franchise → franchising (0.014); best-epoch train–validation accuracy gap +0.003; latency 9.08 ms.

## Lab 4 hypotheses
Investigate a compact CNN–BiLSTM–attention classifier for a better latency/accuracy trade-off. Test component ablations on the locked splits; do not tune on held-out test outcomes. A poor class recall may motivate training-only balancing or harder examples. These are hypotheses, not demonstrated improvements.

## Limitations
Bitext and custom additions are synthetic; public paraphrases may overlap semantically across splits. The custom template families are held apart. Real customer queries and production API integration remain unvalidated. Macro PR-AUC is average precision (AP); latency excludes tokenization and transfer.