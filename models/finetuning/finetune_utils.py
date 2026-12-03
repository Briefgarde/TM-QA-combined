import sys
sys.path.append('../../')
import os
import json
import time
import random
from tqdm import tqdm

import numpy as np
import torch
from torch.optim import AdamW
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import get_linear_schedule_with_warmup

from inference.rerank import rerank, evaluate_reranker_dataset


def set_seed(seed: int):
    """
    Seeds every source of randomness used during pair sampling and training
    (python, numpy, torch CPU and CUDA). Does not force deterministic CUDA
    kernels, so two runs with the same seed can still differ very slightly.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_training_pairs(
    pool_entry: dict,
    model,
    tokenizer,
    threshold: float = 0.5,
    upper_margin: float = 0.15,
    lower_margin: float = None,
    max_positives_per_query: int = 10,
    n_random_negatives: int = 3,
    n_hard_negatives: int = 2,
    batch_size: int = 16,
    device: str = None
) -> list[dict]:
    """
    Builds (query, positive, negative) training triplets for a single pool entry.

    Positives are sentences with relevance_score >= threshold + upper_margin.
    Negatives are sentences with relevance_score <= threshold - lower_margin.
    Sentences in between are excluded (dead zone).

    If the number of positives exceeds max_positives_per_query, a random
    subset is sampled to prevent queries with disproportionately many
    positives from dominating the training set.

    For each positive, pairs are constructed with:
        - n_hard_negatives: negatives scored highest by the pretrained model.
        - n_random_negatives: negatives sampled randomly from the remaining pool.

    NOTE: this version runs the model on every call. For hyperparameter search,
    prefer score_pool (once) + build_pairs_from_scored_pool (per config).

    Args:
        pool_entry             : Single candidate pool entry with 'query' and 'candidates'.
        model                  : Pretrained reranker model for hard negative identification.
        tokenizer              : Associated tokenizer.
        threshold              : Relevance score boundary.
        upper_margin           : Positive boundary is threshold + upper_margin.
        lower_margin           : Negative boundary is threshold - lower_margin.
                                 If None, defaults to upper_margin (symmetric dead zone).
        max_positives_per_query: Maximum number of positives to use per query.
                                 If exceeded, a random sample is taken.
        n_random_negatives     : Number of random negatives per positive.
        n_hard_negatives       : Number of hard negatives per positive.
        batch_size             : Batch size for the pretrained model inference pass.
        device                 : Device for inference. If None, inferred from model.

    Returns:
        List of dicts, each with keys:
            'query'    : Query string.
            'positive' : Positive sentence string.
            'negative' : Negative sentence string.
    """
    if lower_margin is None:
        lower_margin = upper_margin

    positive_threshold = threshold + upper_margin
    negative_threshold = threshold - lower_margin

    candidates = pool_entry['candidates']
    query = pool_entry['query']

    positives = [
        c for c in candidates
        if c['relevance_score'] >= positive_threshold
    ]
    negatives = [
        c for c in candidates
        if c['relevance_score'] <= negative_threshold
    ]

    # No pairs possible if either side is empty
    if not positives or not negatives:
        return []

    # Cap the number of positives to avoid queries with many positives
    # dominating the training set
    if len(positives) > max_positives_per_query:
        positives = random.sample(positives, max_positives_per_query)

    # Run pretrained model on negatives to identify hard negatives
    scored_negatives, _ = rerank(
        query=query,
        candidates=negatives,
        model=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device=device
    )
    # scored_negatives is sorted by predicted_score descending
    # top-n are the hard negatives, the rest are candidates for random sampling
    hard_negatives = scored_negatives[:n_hard_negatives]
    soft_negatives = scored_negatives[n_hard_negatives:]

    pairs = []
    for positive in positives:
        # Pair with hard negatives
        for hard_neg in hard_negatives:
            pairs.append({
                'query': query,
                'positive': positive['sentence'],
                'negative': hard_neg['sentence']
            })

        # Pair with random negatives sampled from soft pool
        n_to_sample = min(n_random_negatives, len(soft_negatives))
        if n_to_sample > 0:
            sampled = random.sample(soft_negatives, n_to_sample)
            for neg in sampled:
                pairs.append({
                    'query': query,
                    'positive': positive['sentence'],
                    'negative': neg['sentence']
                })

    return pairs


# ---------------------------------------------------------------------------
# Cached-score pair construction (for hyperparameter search)
# ---------------------------------------------------------------------------

def score_pool(
    pool: list[dict],
    model,
    tokenizer,
    batch_size: int = 64,
    device: str = None
) -> list[dict]:
    """
    Scores every candidate of every query once with the (pretrained) reranker.

    The output is a superset of what any pair-construction config needs:
    sampling pairs from it (build_pairs_from_scored_pool) requires no model
    pass, so data-recipe hyperparameters can be searched cheaply.

    Args:
        pool       : Candidate pool (list of entries with 'id', 'query', 'candidates').
        model      : Pretrained reranker.
        tokenizer  : Associated tokenizer.
        batch_size : Inference batch size.
        device     : Device for inference. If None, inferred from model.

    Returns:
        List of dicts {'id', 'query', 'candidates'}, where each candidate is
        {'sentence', 'relevance_score', 'predicted_score'}, sorted by
        predicted_score descending.
    """
    scored = []
    for entry in tqdm(pool, desc="Scoring pool with pretrained reranker"):
        ranked = []
        if entry['candidates']:
            ranked, _ = rerank(
                query=entry['query'],
                candidates=entry['candidates'],
                model=model,
                tokenizer=tokenizer,
                batch_size=batch_size,
                device=device
            )
        scored.append({
            'id': entry['id'],
            'query': entry['query'],
            'candidates': [
                {
                    'sentence': c['sentence'],
                    'relevance_score': c['relevance_score'],
                    'predicted_score': c['predicted_score']
                }
                for c in ranked
            ]
        })
    return scored


def sample_training_pairs(
    scored_entry: dict,
    rng: random.Random,
    threshold: float = 0.5,
    upper_margin: float = 0.2,
    lower_margin: float = 0.1,
    max_positives_per_query: int = 10,
    n_hard_negatives: int = 2,
    n_random_negatives: int = 3
) -> list[dict]:
    """
    Same pair-construction logic as build_training_pairs, but reads the
    pretrained scores from a score_pool entry instead of running the model,
    and draws all randomness from `rng` so a given seed reproduces the pairs.

    Each pair also carries the pretrained scores of its two sentences
    ('pos_pretrained_score', 'neg_pretrained_score') and the negative type
    ('hard' / 'random'), used by margin_diagnostic.
    """
    if lower_margin is None:
        lower_margin = upper_margin

    positive_threshold = threshold + upper_margin
    negative_threshold = threshold - lower_margin

    candidates = scored_entry['candidates']
    positives = [c for c in candidates if c['relevance_score'] >= positive_threshold]
    negatives = [c for c in candidates if c['relevance_score'] <= negative_threshold]

    if not positives or not negatives:
        return []

    if max_positives_per_query is not None and len(positives) > max_positives_per_query:
        positives = rng.sample(positives, max_positives_per_query)

    negatives = sorted(negatives, key=lambda c: c['predicted_score'], reverse=True)
    hard_negatives = negatives[:n_hard_negatives]
    soft_negatives = negatives[n_hard_negatives:]

    def make_pair(pos, neg, neg_type):
        return {
            'query_id': scored_entry['id'],
            'query': scored_entry['query'],
            'positive': pos['sentence'],
            'negative': neg['sentence'],
            'pos_pretrained_score': pos['predicted_score'],
            'neg_pretrained_score': neg['predicted_score'],
            'neg_type': neg_type
        }

    pairs = []
    for positive in positives:
        for neg in hard_negatives:
            pairs.append(make_pair(positive, neg, 'hard'))

        n_to_sample = min(n_random_negatives, len(soft_negatives))
        if n_to_sample > 0:
            for neg in rng.sample(soft_negatives, n_to_sample):
                pairs.append(make_pair(positive, neg, 'random'))

    return pairs


def build_pairs_from_scored_pool(
    scored_pool: list[dict],
    seed: int,
    threshold: float = 0.5,
    upper_margin: float = 0.2,
    lower_margin: float = 0.1,
    max_positives_per_query: int = 10,
    n_hard_negatives: int = 2,
    n_random_negatives: int = 3
) -> tuple[list[dict], dict]:
    """
    Builds the full training set from a scored pool for one data recipe.

    Returns:
        pairs : List of pair dicts (see sample_training_pairs).
        stats : Dict with n_queries, n_queries_zero_pairs, n_pairs,
                n_hard_pairs, n_random_pairs.
    """
    rng = random.Random(seed)
    pairs = []
    zero = 0
    for entry in scored_pool:
        entry_pairs = sample_training_pairs(
            scored_entry=entry,
            rng=rng,
            threshold=threshold,
            upper_margin=upper_margin,
            lower_margin=lower_margin,
            max_positives_per_query=max_positives_per_query,
            n_hard_negatives=n_hard_negatives,
            n_random_negatives=n_random_negatives
        )
        if not entry_pairs:
            zero += 1
        pairs.extend(entry_pairs)

    stats = {
        'n_queries': len(scored_pool),
        'n_queries_zero_pairs': zero,
        'n_pairs': len(pairs),
        'n_hard_pairs': sum(1 for p in pairs if p['neg_type'] == 'hard'),
        'n_random_pairs': sum(1 for p in pairs if p['neg_type'] == 'random'),
    }
    return pairs, stats


def margin_diagnostic(pairs: list[dict], margins: list[float]) -> dict:
    """
    Describes the pretrained model's score gap (positive logit - negative
    logit) over the training pairs, to choose sensible loss margins.

    With margin ranking loss, a pair whose gap is already >= margin gives
    zero loss and zero gradient. 'active_fraction' is the share of pairs that
    would still produce a gradient at the start of training for each margin.

    Returns:
        Dict with gap quantiles and active fractions (overall, hard, random).
    """
    def summarize(subset):
        if not subset:
            return None
        gaps = np.array([p['pos_pretrained_score'] - p['neg_pretrained_score'] for p in subset])
        return {
            'n_pairs': int(len(gaps)),
            'gap_quantiles': {
                f'q{int(q * 100):02d}': float(np.quantile(gaps, q))
                for q in [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
            },
            'gap_mean': float(gaps.mean()),
            'gap_std': float(gaps.std()),
            'fraction_misordered': float((gaps < 0).mean()),
            'active_fraction': {str(m): float((gaps < m).mean()) for m in margins},
        }

    pos_scores = np.array([p['pos_pretrained_score'] for p in pairs])
    neg_scores = np.array([p['neg_pretrained_score'] for p in pairs])

    return {
        'logit_scale': {
            'positive_mean': float(pos_scores.mean()), 'positive_std': float(pos_scores.std()),
            'negative_mean': float(neg_scores.mean()), 'negative_std': float(neg_scores.std()),
        },
        'all': summarize(pairs),
        'hard': summarize([p for p in pairs if p['neg_type'] == 'hard']),
        'random': summarize([p for p in pairs if p['neg_type'] == 'random']),
    }


# ---------------------------------------------------------------------------
# Dataset / training
# ---------------------------------------------------------------------------

class RerankerDataset(Dataset):
    """
    Wraps (query, positive, negative) training triplets.

    Tokenization is deferred to the collate function to allow dynamic
    padding per batch rather than padding every item to a fixed length.
    """
    def __init__(self, pairs: list[dict]):
        """
        Args:
            pairs : List of dicts with 'query', 'positive', 'negative' keys,
                    as produced by build_training_pairs.
        """
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx]


def make_collate_fn(tokenizer, max_length: int = 512):
    """
    Returns a collate function that tokenizes (query, sentence) pairs
    for both positive and negative sentences in a batch.

    Args:
        tokenizer  : Reranker tokenizer.
        max_length : Maximum sequence length for truncation.

    Returns:
        A collate function suitable for torch.utils.data.DataLoader.
    """
    def collate_fn(batch: list[dict]):
        queries = [item['query'] for item in batch]
        positives = [item['positive'] for item in batch]
        negatives = [item['negative'] for item in batch]

        pos_encoded = tokenizer(
            queries, positives,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        neg_encoded = tokenizer(
            queries, negatives,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )

        return pos_encoded, neg_encoded

    return collate_fn


def train_step(
    model,
    pos_encoded,
    neg_encoded,
    optimizer,
    scheduler=None,
    margin: float = 1.0,
    max_grad_norm: float = 1.0,
    device: str = None
) -> tuple[float, float]:
    """
    One optimizer step of margin ranking loss on a (positive, negative) batch.

    Returns:
        loss            : Batch loss.
        active_fraction : Share of pairs in the batch with a non-zero loss
                          (pos_score - neg_score < margin).
    """
    if device is None:
        device = next(model.parameters()).device

    pos_encoded = pos_encoded.to(device)
    neg_encoded = neg_encoded.to(device)

    pos_scores = model(**pos_encoded).logits.squeeze(-1)
    neg_scores = model(**neg_encoded).logits.squeeze(-1)

    target = torch.ones_like(pos_scores)
    loss = F.margin_ranking_loss(pos_scores, neg_scores, target, margin=margin)

    optimizer.zero_grad()
    loss.backward()

    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

    optimizer.step()
    if scheduler is not None:
        scheduler.step()

    with torch.no_grad():
        active_fraction = ((pos_scores - neg_scores) < margin).float().mean().item()

    return loss.item(), active_fraction


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler=None,
    margin: float = 1.0,
    max_grad_norm: float = 1.0,
    device: str = None
) -> float:
    """
    Runs one training epoch over the dataloader using margin ranking loss.

    Args:
        model         : Reranker model (will be set to train mode).
        dataloader    : DataLoader yielding (pos_encoded, neg_encoded) batches
                        from make_collate_fn.
        optimizer     : Optimizer (e.g. AdamW).
        scheduler     : Optional learning rate scheduler, stepped per batch.
        margin        : Margin for margin ranking loss.
        max_grad_norm : Maximum gradient norm for clipping. Set to None to disable.
        device        : Device to run on. If None, inferred from model.

    Returns:
        Average loss over the epoch.
    """
    model.train()
    total_loss = 0.0

    for pos_encoded, neg_encoded in tqdm(dataloader, desc="Training"):
        loss, _ = train_step(
            model, pos_encoded, neg_encoded, optimizer, scheduler,
            margin=margin, max_grad_norm=max_grad_norm, device=device
        )
        total_loss += loss

    return total_loss / len(dataloader)


def validate(
    model,
    tokenizer,
    val_pool: list[dict],
    threshold: float = 0.5,
    k_values: list[int] = [5, 10, 15, 20],
    batch_size: int = 16,
    device: str = None
) -> dict:
    """
    Evaluates the reranker on the validation pool using the existing
    rerank and evaluate_reranker_dataset functions.

    Args:
        model      : Reranker model (will be set to eval mode).
        tokenizer  : Associated tokenizer.
        val_pool   : Validation candidate pool, list of entries with
                     'query' and 'candidates'.
        threshold  : Relevance score threshold for binary labels. This defines
                     the metric: keep it fixed across all runs.
        k_values   : k values for @k metrics.
        batch_size : Batch size for rerank inference.
        device     : Device for inference. If None, inferred from model.

    Returns:
        Dict of macro-averaged metrics, same structure as
        evaluate_reranker_dataset's output (includes NDCG@k, MAP, MRR,
        P@k, R@k, F1@k, avg_reranker_time_ms, avg_reranker_input_tokens).
    """
    model.eval()

    scored_list = []
    metadata_list = []

    for entry in tqdm(val_pool, desc="Validating", leave=False):
        ranked, meta = rerank(
            query=entry['query'],
            candidates=entry['candidates'],
            model=model,
            tokenizer=tokenizer,
            batch_size=batch_size,
            device=device
        )
        scored_list.append(ranked)
        metadata_list.append(meta)

    metrics = evaluate_reranker_dataset(
        scored_list, metadata_list,
        threshold=threshold,
        k_values=k_values
    )

    return metrics


def finetune_reranker(
    model,
    tokenizer,
    dataset,
    val_pool: list[dict],
    output_dir: str,
    epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 1e-5,
    warmup_ratio: float = 0.1,
    margin: float = 1.0,
    max_grad_norm: float = 1.0,
    val_threshold: float = 0.5,
    k_values: list[int] = [5, 10, 15, 20],
    val_batch_size: int = 16,
    early_stopping_patience: int = 2,
    device: str = None,
    metadata: dict = None,
    max_steps: int = None,
    eval_every_steps: int = None,
    selection_metric: str = "NDCG@10",
    seed: int = None,
    save_checkpoint: bool = True
) -> dict:
    """
    Finetunes the reranker with margin ranking loss, validating periodically
    and saving the best checkpoint by validation `selection_metric`.

    Training length is either `epochs` (default) or `max_steps` if given.
    Validation happens every `eval_every_steps` optimizer steps, or at the end
    of each epoch if None. Early stopping counts validations, not epochs.
    The LR schedule (linear warmup + linear decay) spans the full step budget,
    whether or not early stopping triggers.

    The history JSON is rewritten after every validation (with
    'status': 'running'), so a job killed by a time limit still leaves usable
    results; it ends with 'status': 'done'.

    Args:
        model                  : Reranker model.
        tokenizer              : Associated tokenizer.
        dataset                : RerankerDataset wrapping training pairs.
        val_pool               : Validation candidate pool.
        output_dir             : Directory to save the best checkpoint and history.
        epochs                 : Number of training epochs (ignored if max_steps is set).
        batch_size             : Training batch size.
        learning_rate          : Peak learning rate for AdamW.
        warmup_ratio           : Fraction of total steps used for linear warmup.
        margin                 : Margin for margin ranking loss.
        max_grad_norm          : Gradient clipping norm.
        val_threshold          : Relevance score threshold for validation labels
                                 (defines the metric, keep it fixed).
        k_values               : k values for validation @k metrics.
        val_batch_size         : Batch size for validation rerank inference.
        early_stopping_patience: Number of validations without improvement
                                 before stopping early.
        device                 : Device to run on. If None, inferred from model.
        metadata               : Optional additional metadata stored with the results.
        max_steps              : Total optimizer steps. Overrides epochs if set.
        eval_every_steps       : Validate every N steps. None = every epoch.
        selection_metric       : Validation metric used for checkpoint selection
                                 and early stopping.
        seed                   : Seeds the DataLoader shuffling order.
        save_checkpoint        : Save the best model to output_dir/best_model.
                                 Disable for cheap search runs to save disk.

    Returns:
        Dict with 'history' (list of per-validation records), 'best_step',
        'best_epoch', 'best_score', 'best_val_metrics', and run information.
    """
    if device is None:
        device = next(model.parameters()).device

    os.makedirs(output_dir, exist_ok=True)
    history_path = os.path.join(output_dir, "training_history.json")

    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer),
        generator=generator
    )

    steps_per_epoch = len(dataloader)
    if steps_per_epoch == 0:
        raise ValueError("Training dataset is empty: no pairs to train on.")
    total_steps = max_steps if max_steps is not None else steps_per_epoch * epochs
    eval_every = eval_every_steps if eval_every_steps is not None else steps_per_epoch

    optimizer = AdamW(model.parameters(), lr=learning_rate)
    warmup_steps = int(total_steps * warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )

    history = []
    best_score = -1.0
    best_step = -1
    best_val_metrics = None
    evals_without_improvement = 0
    stopped_early = False

    def build_result(status):
        ret = {
            "status": status,
            "selection_metric": selection_metric,
            "best_step": best_step,
            "best_epoch": best_step / steps_per_epoch if best_step > 0 else None,
            "best_score": best_score,
            "best_val_metrics": best_val_metrics,
            "stopped_early": stopped_early,
            "steps_run": step,
            "total_steps_budget": total_steps,
            "steps_per_epoch": steps_per_epoch,
            "n_train_pairs": len(dataset),
            "history": history,
        }
        if metadata:
            ret["metadata"] = metadata
        return ret

    step = 0
    running_loss = 0.0
    running_active = 0.0
    n_since_eval = 0
    start = time.perf_counter()
    pbar = tqdm(total=total_steps, desc="Training")

    model.train()
    while step < total_steps and not stopped_early:
        for pos_encoded, neg_encoded in dataloader:
            loss, active = train_step(
                model, pos_encoded, neg_encoded, optimizer, scheduler,
                margin=margin, max_grad_norm=max_grad_norm, device=device
            )
            step += 1
            running_loss += loss
            running_active += active
            n_since_eval += 1
            pbar.update(1)

            if step % eval_every == 0 or step == total_steps:
                val_metrics = validate(
                    model=model,
                    tokenizer=tokenizer,
                    val_pool=val_pool,
                    threshold=val_threshold,
                    k_values=k_values,
                    batch_size=val_batch_size,
                    device=device
                )
                model.train()  # rerank() switches the model to eval mode

                current = val_metrics[selection_metric]
                history.append({
                    "step": step,
                    "epoch": step / steps_per_epoch,
                    "train_loss": running_loss / n_since_eval,
                    "active_pair_fraction": running_active / n_since_eval,
                    "lr": scheduler.get_last_lr()[0],
                    "elapsed_s": time.perf_counter() - start,
                    "val_metrics": val_metrics
                })
                pbar.write(
                    f"step {step}/{total_steps} | loss {running_loss / n_since_eval:.4f} | "
                    f"active {running_active / n_since_eval:.2f} | val {selection_metric} {current:.4f}"
                )
                running_loss, running_active, n_since_eval = 0.0, 0.0, 0

                if current > best_score:
                    best_score = current
                    best_step = step
                    best_val_metrics = val_metrics
                    evals_without_improvement = 0
                    if save_checkpoint:
                        best_path = os.path.join(output_dir, "best_model")
                        model.save_pretrained(best_path)
                        tokenizer.save_pretrained(best_path)
                        pbar.write(f"New best model saved at step {step}")
                else:
                    evals_without_improvement += 1
                    if evals_without_improvement >= early_stopping_patience:
                        stopped_early = True
                        pbar.write(f"Early stopping at step {step}")

                with open(history_path, "w", encoding="utf-8") as f:
                    json.dump(build_result("running"), f, indent=2)

            if step >= total_steps or stopped_early:
                break

    pbar.close()

    ret = build_result("done")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(ret, f, indent=2)

    return ret
