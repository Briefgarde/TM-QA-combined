# Result analysis (master thesis)

Analysis of every final result under `evaluation/result/`, along two axes:

| Notebook | Axis |
|---|---|
| `01_performance.ipynb` | retrieval and answer quality: P/R/F1, NDCG@k, MAP, MRR; EM, F1, ROUGE, BERTScore; significance tests |
| `02_compression_cost.ipynb` | compression (context kept), cost (tokens, time) and the quality / cost trade-off |

The notebooks run in the `tmqa` env, from this folder.

## Data: `load_results.py`

```python
from load_results import load_generation, load_reranker, load_sources
gen = load_generation()            # add text=True for query / generated / gold answer
rr  = load_reranker()
src = load_sources()
```

**`gen`**: one row per (dataset, condition, k, query), about 89k rows.
- `condition` is one of:
  - `none`, `full`, `random`, `gold` (gold exists for BioASQ only);
  - the reranker's short name for reranked runs: `MedCPT` (B0), `MedCPT-FT` (B1), `MiniLM-L6`, `bge-m3`.
- `k` is 0 for `none` and `full`.
- Columns: the metrics, `prompt_tokens`, `generated_tokens`, `generation_time_ms`.

**`rr`**: one row per (dataset, reranker, threshold, query).
- Columns: the ranking metrics, `reranker_time_ms`, `reranker_input_tokens`, `n_candidates`, `n_relevant`.
- The ranking metrics are NaN on PubMedQA, because those pools have no sentence labels.

**`src`**: every result file, with:
- `loaded`: used, plus the result of its check;
- `skipped`: a partial file (shard or DEBUG_N run);
- `duplicate`: an older copy of a run that is already loaded.

The two tables join on (dataset, reranker, query_id).

**Cache:** tables are cached in `cache/` (parquet, not in git) and rebuilt automatically when a result file changes. To rebuild by hand, run `python load_results.py --force`. It reads about 2 GB of JSON, so run it on a compute node.

**Checks:** for every file, the loaded per-query values must reproduce the averages stored in the file, or loading fails.

## Folders

- `figures/`: exported figures, for the thesis
- `tables/`: exported tables (CSV / LaTeX)

## Known caveats

- **Wall-clock times are rough:**
  - generation ran in batches of 4, on mixed GPU nodes, with no warmup;
  - token counts are the reliable cost measure;
  - a dedicated timing rerun (no batching, with warmup passes) is planned.
- **`full` mode is truncated** to `maxContextToken = 768` tokens of context.
- **`random` uses a single seed (42).**
