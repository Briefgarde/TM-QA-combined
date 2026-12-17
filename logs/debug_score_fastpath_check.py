"""Check the single-token fast path of score_decisions.score_options (run from evaluation/)."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, ".."); sys.path.insert(0, ".")
import numpy as np, torch
import score_decisions as sd
from models.load_reranker import load_genLM
from models.generators import DECISION_INSTRUCTION

# 1. Qwen-3B fast path vs unbatched full-model reference
model, tok = load_genLM("Qwen/Qwen2.5-3B-Instruct", torch_dtype=torch.float32)
for rel in ["PubMedQA_Oracle/generation/Qwen2.5-3B/full", "PubMedQA_RAG/generation/Qwen2.5-3B/full",
            "BioASQ-training14b/generation/Qwen2.5-3B/reranked_MedCPT-FT"]:
    f = sorted(glob.glob(f"result/{rel}/*.json"))[0]
    run = json.load(open(f)); gm = run["generationMetadata"] if "generationMetadata" in run else run["metadata"]["generationMetadata"]
    opts = sd.OPTIONS[run["metadata"]["dataset"]]
    labels = sd.load_labels(run["metadata"]["dataset"], run["metadata"]["pool_path"])
    qs = [q for q in run["per_query_results"] if labels.get(q["id"]) in opts][:6]
    prompts = [sd.with_instruction(q["prompt"], gm["answer_instruction"], DECISION_INSTRUCTION[len(opts)]) for q in qs]
    variants = sd.option_variants(opts, chat=True)
    fast = sd.score_options(model, tok, prompts, variants, batch_size=16, max_batch_tokens=32768)
    ref = np.zeros_like(fast)
    for i, p in enumerate(prompts):
        ids = torch.tensor([tok.encode(p, add_special_tokens=False)], device="cuda")
        with torch.no_grad():
            lp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), -1)
        for j, vs in enumerate(variants):
            ref[i, j] = torch.logsumexp(lp[[tok.encode(v, add_special_tokens=False)[0] for v in vs]], 0).item()
    lens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
    print(f"{rel:55s} prompt tokens {min(lens)}-{max(lens)}  max |fast - ref| = {np.abs(fast - ref).max():.2e}  "
          f"same argmax {(fast.argmax(1) == ref.argmax(1)).sum()}/{len(prompts)}")
del model; torch.cuda.empty_cache()

# 2. BioMedLM (multi-token path): rescore 20 queries, compare with the stored decision file
model, tok = load_genLM("stanford-crfm/BioMedLM", torch_dtype=torch.float32)
for rel in ["PubMedQA_Oracle/decision/none", "PubMedQA_RAG/decision/reranked_MedCPT-FT"]:
    dec_f = sorted(glob.glob(f"result/{rel}/*_decision.json"))[-1]
    dec = json.load(open(dec_f))
    gen_f = sd.RESULT_DIR / dec["metadata"]["decisionMetadata"]["source_generation_file"]
    out = Path("/tmp") / "fastpath_check.json"
    sd.score_run(gen_f, model, tok, out, debug_n=20, batch_size=16)
    new = json.load(open(out))["per_query_results"]
    old = {q["id"]: q for q in dec["per_query_results"]}
    diff = max(abs(q["logp"][o] - old[q["id"]]["logp"][o]) for q in new for o in q["logp"])
    print(f"BioMedLM {rel:45s} 20 queries: max |new - stored| logp = {diff:.2e}")
