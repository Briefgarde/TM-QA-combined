# B1 — official finetuned reranker (MedCPT-FT)

This is the finetuned reranker used for every B1 run. Load it with
`load_reranker("../models/B1_MedCPT-FT")` from `evaluation/`, or set
`MODEL_NAME_RERANKER=../models/B1_MedCPT-FT`.

The weights (`model.safetensors`) are not in git (see `.gitignore`).

## Provenance

- Base model: `ncbi/MedCPT-Cross-Encoder`, finetuned on the BioASQ train split.
- Selected by the staged hyperparameter search (`models/finetuning/hp_search.py`,
  stages noise → A → B → C, Dec 2026). The config was chosen on validation only.
- Copy of `models/finetuning/finetuningResult/hp_search/C/lr3e-05_m4-0_bs16_wu0-1_h0_r3_p20_full_s1/best_model`.
  This is seed 1, the middle of the 3 seeds on validation. `training_history.json` is that run's history.

| Hyperparameter | Value |
|---|---|
| learning rate | 3e-5 |
| margin (MarginRankingLoss) | 4.0 |
| batch size | 16 |
| warmup ratio / max grad norm | 0.1 / 1.0 |
| hard / random negatives per positive | 0 / 3 |
| max positives per query | 20 |
| positive / negative thresholds | relevance ≥ 0.7 / ≤ 0.4 |
| training | full train set, best of max 20k steps by val NDCG@10 |

## Scores

- Val NDCG@10 at threshold 0.5:
  - pretrained MedCPT: 0.622
  - this config, mean of the 3 seeds: 0.8016 ± 0.0009
- Test (BioASQ test pool, 572 queries; `finetuningResult/hp_search/test_evaluation.json`):
  - NDCG@10: pretrained 0.610, this seed 0.799, seed average 0.797
  - Gain of the seed average over pretrained: +0.187, 95% CI [+0.168, +0.206], p < 1e-4
