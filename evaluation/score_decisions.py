"""
Decision scoring: yes / no / maybe accuracy of the generator, read from its next-token
probabilities instead of its free-text answers.

For every query of an existing generation run, the exact prompt of that run (same context,
same truncation) is reused with a decision instruction instead of the free-text one:
  - BioMedLM (plain prompt): the final "Answer:" becomes "Answer (yes or no):"
  - chat models (models/generators.py): the answer instruction of the system message ("Reply with
    a short answer of one or two sentences...") becomes "Reply with one word: yes or no."
The generator that produced the run then scores each option with one forward pass per option
string: log P(option | prompt), summed over the option's tokens (BioMedLM splits " yes" and
" maybe" in two tokens). BioMedLM continues the prompt, so its options are " yes", " no",
" maybe"; a chat model starts its own turn, so its options are "Yes" and "yes" (etc.), whose
probabilities are added. Nothing is generated.

Per query it saves:
  - logp        : log P(option | prompt) of each option
  - option_mass : total probability of the options before renormalisation; a low value means
                  the model does not treat the prompt as a yes/no question
  - p_raw       : the option probabilities renormalised to sum to 1; pred_raw = argmax
  - p_cal       : contextual calibration (Zhao et al., 2021): p_raw divided by the option
                  probabilities for a content-free prompt (question and context = "N/A"),
                  renormalised; pred_cal = argmax

Questions and labels:
  - PubMedQA Oracle : all queries, options yes / no / maybe (label: final_decision)
  - PubMedQA RAG    : all queries, options yes / no         (label: final_decision)
  - BioASQ          : only the yes/no questions (type "yesno" in training14b.json), yes / no

Input: every complete generation run (status "loaded" in result/analysis load_sources()).
Output: result/<dataset>/decision/<run folder>/<run file>_decision.json, with averaged metrics
(accuracy, macro-F1, balanced accuracy for raw and calibrated predictions, mean probability of
the correct label, mean option mass, majority-class baseline). Runs already scored are skipped.

Run from evaluation/ (like testingScript.py), on a GPU node:

    python score_decisions.py                                    # everything
    python score_decisions.py --datasets PubMedQA_Oracle --conditions none gold MedCPT --ks 0 1 3
    python score_decisions.py --debug-n 10                        # 10 labelled queries per run,
                                                                 # written to result/debug/
    python score_decisions.py --generator Qwen2.5-3B             # the runs of another generator

dtype: float32 by default (fp16 / bf16 rounding can flip near-tied options). Qwen2.5-7B in
float32 needs ~31 GB: use an A100 (40 GB), or --dtype bfloat16 on a 24 GB GPU.
"""
import os
import sys
import json
import math
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, balanced_accuracy_score

EVAL_DIR = Path(__file__).resolve().parent
REPO_DIR = EVAL_DIR.parent
RESULT_DIR = EVAL_DIR / "result"
sys.path.insert(0, str(REPO_DIR))
sys.path.insert(0, str(RESULT_DIR / "analysis"))

from models.load_reranker import load_genLM            # noqa: E402
from models.generators import SHORT_TO_NAME, DECISION_INSTRUCTION, chat_renderer  # noqa: E402
from load_results import load_sources                   # noqa: E402

BIOASQ_RAW = REPO_DIR / "data" / "BioASQ-training14b" / "training14b.json"
OPTIONS = {
    "BioASQ-training14b": ["yes", "no"],
    "PubMedQA_Oracle": ["yes", "no", "maybe"],
    "PubMedQA_RAG": ["yes", "no"],
}
CUE = {2: "Answer (yes or no):", 3: "Answer (yes, no, or maybe):"}
ANSWER_END = "Answer:"
CONTENT_FREE = "N/A"


# ----------------------------------------------------------------------------- labels

def load_labels(dataset, pool_path):
    """{query id: label} for the questions that have a yes/no(/maybe) label."""
    if dataset == "BioASQ-training14b":
        with open(BIOASQ_RAW, encoding="utf-8") as f:
            raw = json.load(f)["questions"]
        return {q["id"]: str(q["exact_answer"]).strip().lower()
                for q in raw if q["type"] == "yesno"}
    with open(EVAL_DIR / pool_path, encoding="utf-8") as f:
        pool = json.load(f)
    return {e["id"]: str(e["final_decision"]).strip().lower() for e in pool}


# ----------------------------------------------------------------------------- scoring

def with_cue(prompt, cue):
    if not prompt.endswith(ANSWER_END):
        raise ValueError(f"prompt does not end with {ANSWER_END!r}: ...{prompt[-80:]!r}")
    return prompt[: -len(ANSWER_END)] + cue


def with_instruction(prompt, answer_instruction, decision_instruction):
    """Chat prompt: swap the free-text answer instruction (in the system message) for the decision one."""
    if prompt.count(answer_instruction) != 1:
        raise ValueError(f"answer instruction found {prompt.count(answer_instruction)} times in the prompt "
                         f"(expected once): {answer_instruction!r}")
    return prompt.replace(answer_instruction, decision_instruction)


def option_variants(options, chat):
    """Strings scored for each option. Plain prompt: the continuation " yes". Chat: the assistant
    turn starts right after the template, so "Yes" or "yes" (their probabilities are added)."""
    if chat:
        return [[o.capitalize(), o] for o in options]
    return [[" " + o] for o in options]


def _batches(jobs, batch_size, max_batch_tokens):
    """Consecutive batches of at most batch_size sequences and batch_size x longest <= max_batch_tokens
    (jobs are sorted by length, so long prompts, e.g. 'full' contexts, go in smaller batches)."""
    batch = []
    for job in jobs:
        width = max([len(job[2])] + [len(j[2]) for j in batch])
        if batch and (len(batch) >= batch_size or width * (len(batch) + 1) > max_batch_tokens):
            yield batch
            batch = []
        batch.append(job)
    if batch:
        yield batch


@torch.no_grad()
def score_options(model, tokenizer, prompts, variants, batch_size=8, max_batch_tokens=32768):
    """
    log P(option | prompt) for every prompt and option, summed over the option's tokens.
    variants: one list of strings per option (option_variants); the probabilities of the strings
    of an option are added (logsumexp). Returns an array (n_prompts, n_options).

    Sequences are right-padded: with causal attention, padding after a sequence does not change
    the scores of its own tokens, and position ids stay 0..len-1 for the real tokens.
    Only the hidden states that predict option tokens go through the LM head (saves memory).

    Fast path: if every option string is a single token (true for the chat models' "Yes" / "yes"
    / "No" / ..., not for BioMedLM's " yes"), each prompt is run once and all the strings are
    read from the same next-token distribution (same values, 4-6x fewer forward passes).
    Otherwise one sequence per (prompt, string).
    """
    device = next(model.parameters()).device
    strings = [(j, v) for j, vs in enumerate(variants) for v in vs]  # (option index, string)
    string_ids = [tokenizer.encode(v, add_special_tokens=False) for _, v in strings]
    single_token = all(len(ids) == 1 for ids in string_ids)
    cfg = model.config.get_text_config()  # multimodal models (MedGemma) keep it in text_config
    max_len = getattr(cfg, "n_positions", None) or getattr(cfg, "max_position_embeddings", 1024)

    jobs = []  # (prompt index, string index or None (fast path), token ids, n prompt tokens)
    for i, p in enumerate(prompts):
        p_ids = tokenizer.encode(p, add_special_tokens=False)
        if single_token:
            if len(p_ids) + 1 > max_len:
                raise ValueError(f"prompt {i} = {len(p_ids)} tokens, + 1 > {max_len}")
            jobs.append((i, None, p_ids, len(p_ids)))
            continue
        for s_idx, o_ids in enumerate(string_ids):
            ids = p_ids + o_ids
            if len(ids) > max_len:
                raise ValueError(f"prompt {i} + option {strings[s_idx][1]!r} = {len(ids)} tokens > {max_len}")
            jobs.append((i, s_idx, ids, len(p_ids)))
    jobs.sort(key=lambda x: len(x[2]))  # similar lengths together: less padding

    base, head = model.base_model, model.get_output_embeddings()
    pad_id = tokenizer.pad_token_id
    first_tokens = torch.tensor([ids[0] for ids in string_ids], device=device)
    per_string = np.zeros((len(prompts), len(strings)))
    for batch in _batches(jobs, batch_size, max_batch_tokens):
        width = max(len(ids) for _, _, ids, _ in batch)
        input_ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, (_, _, ids, _) in enumerate(batch):
            input_ids[r, :len(ids)] = torch.tensor(ids)
            mask[r, :len(ids)] = 1
        hidden = base(input_ids=input_ids.to(device), attention_mask=mask.to(device)).last_hidden_state
        for r, (i, j, ids, n_p) in enumerate(batch):
            if j is None:
                # fast path: the last prompt position predicts the (single) option token
                logp = torch.log_softmax(head(hidden[r, n_p - 1]).float(), dim=-1)
                per_string[i] = logp[first_tokens].cpu().numpy()
                continue
            # hidden state at position t predicts token t+1: positions n_p-1 .. len-2 predict the option
            pos = torch.arange(n_p - 1, len(ids) - 1, device=device)
            logits = head(hidden[r, pos]).float()
            logp = torch.log_softmax(logits, dim=-1)
            targets = torch.tensor(ids[n_p:], device=device)
            per_string[i, j] = logp.gather(1, targets[:, None]).sum().item()
    out = np.full((len(prompts), len(variants)), -np.inf)
    for s_idx, (j, _) in enumerate(strings):
        out[:, j] = np.logaddexp(out[:, j], per_string[:, s_idx])
    return out


def normalise(logp):
    """Softmax over the options (rows)."""
    z = logp - logp.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------------------- one run

def decision_metrics(labels, pred, p, options):
    labels, pred = np.array(labels), np.array(pred)
    idx = np.array([options.index(l) for l in labels])
    return {
        "accuracy": float((labels == pred).mean()),
        "macro_f1": float(f1_score(labels, pred, labels=options, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "mean_p_correct": float(p[np.arange(len(idx)), idx].mean()),
    }


def score_run(gen_path, model, tokenizer, out_path, debug_n=None, batch_size=8, max_batch_tokens=32768):
    with open(gen_path, encoding="utf-8") as f:
        run = json.load(f)
    meta = run["metadata"]
    dataset = meta["dataset"]
    options = OPTIONS[dataset]
    gm = meta["generationMetadata"]
    chat = bool(gm.get("use_chat_template", False))
    variants = option_variants(options, chat)
    if chat:
        cue = DECISION_INSTRUCTION[len(options)]
        to_decision = lambda p: with_instruction(p, gm["answer_instruction"], cue)  # noqa: E731
    else:
        cue = CUE[len(options)]
        to_decision = lambda p: with_cue(p, cue)  # noqa: E731

    labels = load_labels(dataset, meta["pool_path"])
    queries = [q for q in run["per_query_results"] if labels.get(q["id"]) in options]
    if debug_n:
        queries = queries[:debug_n]
    if not queries:
        raise ValueError(f"no labelled query in {gen_path}")

    prompts = [to_decision(q["prompt"]) for q in queries]
    logp = score_options(model, tokenizer, prompts, variants, batch_size, max_batch_tokens)
    p_raw = normalise(logp)

    # contextual calibration: same template, content-free question (and context)
    template = gm["prompt_template"]
    if chat:
        render = chat_renderer(tokenizer, gm["system_prompt"], template)
        cf_prompt = to_decision(render(CONTENT_FREE, CONTENT_FREE))
    else:
        cf_prompt = to_decision(template.format(context=CONTENT_FREE, query=CONTENT_FREE))
    p_cf = normalise(score_options(model, tokenizer, [cf_prompt], variants))[0]
    p_cal = p_raw / p_cf
    p_cal = p_cal / p_cal.sum(axis=1, keepdims=True)

    y = [labels[q["id"]] for q in queries]
    pred_raw = [options[i] for i in p_raw.argmax(axis=1)]
    pred_cal = [options[i] for i in p_cal.argmax(axis=1)]
    mass = np.exp(logp).sum(axis=1)
    majority = max(set(y), key=y.count)

    per_query = [{
        "id": q["id"], "label": y[n],
        "logp": dict(zip(options, logp[n].tolist())),
        "option_mass": float(mass[n]),
        "p_raw": dict(zip(options, p_raw[n].tolist())), "pred_raw": pred_raw[n],
        "p_cal": dict(zip(options, p_cal[n].tolist())), "pred_cal": pred_cal[n],
    } for n, q in enumerate(queries)]

    metrics = {
        "n_queries": len(queries),
        "label_distribution": {o: y.count(o) for o in options},
        "majority_label": majority,
        "majority_baseline_accuracy": y.count(majority) / len(y),
        "mean_option_mass": float(mass.mean()),
        "raw": decision_metrics(y, pred_raw, p_raw, options),
        "calibrated": decision_metrics(y, pred_cal, p_cal, options),
        "pred_distribution_raw": {o: pred_raw.count(o) for o in options},
        "pred_distribution_cal": {o: pred_cal.count(o) for o in options},
    }
    result = {
        "metadata": {
            **meta,
            "decisionMetadata": {
                "source_generation_file": str(Path(gen_path).relative_to(RESULT_DIR)),
                "model": gm["modelGenName"], "options": options, "option_strings": variants,
                "cue": cue, "content_free_prompt": cf_prompt,
                "p_content_free": dict(zip(options, p_cf.tolist())),
                "dtype": str(next(model.parameters()).dtype), "debug_n": debug_n, "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            },
        },
        "metrics": metrics,
        "per_query_results": per_query,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return metrics


# ----------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=list(OPTIONS))
    parser.add_argument("--conditions", nargs="+", default=None, help="default: all")
    parser.add_argument("--ks", nargs="+", type=int, default=None, help="default: all (0 = none / full)")
    parser.add_argument("--debug-n", type=int, default=None, help="labelled queries per run; output to result/debug/")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-batch-tokens", type=int, default=32768,
                        help="cap on batch size x longest sequence (long 'full' prompts go in smaller batches)")
    parser.add_argument("--generator", default="BioMedLM", choices=sorted(SHORT_TO_NAME),
                        help="score the runs of this generator, with this generator")
    parser.add_argument("--dtype", default="float32", choices=["float32", "bfloat16", "float16"],
                        help="float32 by default: fp16 rounding (~1e-2 nats) can flip near-tied options")
    parser.add_argument("--force", action="store_true", help="rescore runs that already have a decision file")
    args = parser.parse_args()

    src = load_sources()
    runs = src[(src["kind"] == "generation") & (src["status"] == "loaded") & src["dataset"].isin(args.datasets)
               & (src["generator"] == args.generator)]
    if args.conditions:
        runs = runs[runs["condition"].isin(args.conditions)]
    if args.ks is not None:
        runs = runs[runs["k"].isin(args.ks)]
    if runs.empty:
        sys.exit("no generation run matches the selection")

    debug_root = None
    if args.debug_n:
        debug_root = RESULT_DIR / "debug" / f"{datetime.now():%Y-%m-%d}_decision_n{args.debug_n}"

    model, tokenizer = load_genLM(SHORT_TO_NAME[args.generator], torch_dtype=getattr(torch, args.dtype))
    print(f"{len(runs)} runs to score")
    for _, r in runs.iterrows():
        gen_path = RESULT_DIR / r["path"]
        rel = Path(r["path"])                                  # <dataset>/generation/<folder>/<file>
        out_rel = Path(rel.parts[0], "decision", *rel.parts[2:-1], rel.stem + "_decision.json")
        out_path = (debug_root or RESULT_DIR) / out_rel
        if out_path.exists() and not args.force:
            print(f"skip (exists): {out_rel}")
            continue
        m = score_run(gen_path, model, tokenizer, out_path, args.debug_n, args.batch_size, args.max_batch_tokens)
        print(f"{r['dataset']:20s} {args.generator:12s} {str(r['condition']):10s} k={int(r['k'])}  n={m['n_queries']:4d}  "
              f"acc raw {m['raw']['accuracy']:.3f} / cal {m['calibrated']['accuracy']:.3f}  "
              f"macroF1 raw {m['raw']['macro_f1']:.3f} / cal {m['calibrated']['macro_f1']:.3f}  "
              f"majority {m['majority_baseline_accuracy']:.3f}  mass {m['mean_option_mass']:.3f}  "
              f"-> {out_path.relative_to(RESULT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
