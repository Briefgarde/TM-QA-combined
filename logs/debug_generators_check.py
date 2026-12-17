"""
One-off debug checks for a new generator (run from evaluation/ after the debug pipeline runs):
  1. batched (left-padded) greedy generation == one prompt at a time
  2. peak GPU memory and time on the 8 longest RAG 'full' prompts (MAX_CONTEXT_TOKEN budget)
  3. decision scoring (score_decisions.score_run) on the debug generation files of this generator
Usage: python ../logs/debug_generators_check.py <HF model name> <debug result root>
"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, "..")
sys.path.insert(0, ".")  # evaluation/ (score_decisions)
import torch

from models.load_reranker import load_genLM
from models.generators import generator_profile, chat_renderer, SYSTEM_PROMPT, USER_TEMPLATE
from inference.assemble_context import assemble_context
from inference.generate import generate_dataset_batch
import score_decisions as sd

name, debug_root = sys.argv[1], Path(sys.argv[2]).absolute()  # absolute: relative_to(RESULT_DIR) below
prof = generator_profile(name)
BUDGET = 8192 - 256

model, tok = load_genLM(name, torch_dtype=getattr(torch, prof["dtype"]))
print(type(model).__name__, next(model.parameters()).dtype, f"{torch.cuda.memory_allocated() / 2**30:.1f} GiB weights")
render = chat_renderer(tok, SYSTEM_PROMPT, USER_TEMPLATE)

pool = json.load(open("../data/PubMedQA/pubmedqa_rag_pool_fixed.json"))[:200]
ctxs = [assemble_context(e, None, None, tok, mode="full", max_context_tokens=BUDGET, prompt_renderer=render) for e in pool]
ctxs = sorted(ctxs, key=lambda c: -c["context_token_count"])[:8]
print("prompt tokens:", [c["context_token_count"] for c in ctxs])

# 1 + 2: batch of 8 vs one at a time
torch.cuda.reset_peak_memory_stats()
t0 = time.perf_counter()
batched = generate_dataset_batch(ctxs, model, tok, max_new_tokens=256, repetition_penalty=1.0,
                                 use_newline_stop=False, batch_size=4, add_special_tokens=False)
t_batch = time.perf_counter() - t0
peak = torch.cuda.max_memory_allocated() / 2**30
t0 = time.perf_counter()
single = generate_dataset_batch(ctxs, model, tok, max_new_tokens=256, repetition_penalty=1.0,
                                use_newline_stop=False, batch_size=1, add_special_tokens=False)
t_single = time.perf_counter() - t0
same = sum(b["generated"] == s["generated"] for b, s in zip(batched, single))
print(f"batch 4: {t_batch:.1f}s, peak {peak:.1f} GiB | batch 1: {t_single:.1f}s | identical outputs {same}/8")
for b, s in zip(batched, single):
    flag = "SAME" if b["generated"] == s["generated"] else "DIFF"
    print(f"  [{flag}] {b['generated_tokens']:3d} tok  batched: {b['generated'][:150]!r}")
    if flag == "DIFF":
        print(f"         {s['generated_tokens']:3d} tok  single : {s['generated'][:150]!r}")

# 3: decision scoring on this generator's debug generation files
files = sorted(p for p in debug_root.rglob("*.json")
               if f"/{prof['short']}/" in str(p) and "/generation/" in str(p) and not p.is_relative_to(debug_root / "decision"))
print(f"\n{len(files)} debug generation files for {prof['short']}")
for f in files:
    rel = f.relative_to(sd.RESULT_DIR)
    out = debug_root / "decision" / f.relative_to(debug_root)
    m = sd.score_run(sd.RESULT_DIR / rel, model, tok, out, debug_n=None, batch_size=8)
    print(f"  {str(f.relative_to(debug_root)):90s} n={m['n_queries']:3d} acc raw {m['raw']['accuracy']:.2f} "
          f"cal {m['calibrated']['accuracy']:.2f}  majority {m['majority_baseline_accuracy']:.2f}  "
          f"mass {m['mean_option_mass']:.3f}  pred {m['pred_distribution_raw']}")
