import sys
sys.path.append('../')
# so that it sits at the root of the program. 

from models.load_reranker import load_reranker, load_genLM
from models.generators import (generator_profile, chat_renderer, SYSTEM_PROMPT, SYSTEM_PROMPT_NO_CONTEXT,
                               USER_TEMPLATE, USER_TEMPLATE_NO_CONTEXT, ANSWER_INSTRUCTION)
from saveResult import save_results_reranker, save_result_generation
from inference.rerank import rerank, evaluate_reranker_dataset
from inference.generate import generate_dataset_batch, evaluate_generation_dataset
from inference.assemble_context import assemble_context_dataset, VALID_MODES, TOP_K_MODES
import json
from tqdm import tqdm
import os
import torch


def env_bool(name: str, default: bool) -> bool:
    """
    Reads an environment variable as a boolean.
    Env variables are always strings, and bool("false") / bool("0") is True in Python
    (any non-empty string is truthy), so the string has to be compared explicitly.
    Accepts true/1/yes and false/0/no (case-insensitive); unset or empty -> default.
    """
    value = os.environ.get(name)
    if not value:
        return default
    value = value.strip().lower()
    if value in ("true", "1", "yes"):
        return True
    if value in ("false", "0", "no"):
        return False
    raise ValueError(f"Env variable {name} must be true/false/1/0/yes/no, got '{value}'")


DEBUG_N = int(os.environ["DEBUG_N"]) if os.environ.get("DEBUG_N") else None
# Query range pool[START_IDX:END_IDX], to split a long run into shards (see mergeShards.py).
START_IDX = int(os.environ["START_IDX"]) if os.environ.get("START_IDX") else None
END_IDX = int(os.environ["END_IDX"]) if os.environ.get("END_IDX") else None
USE_PRECOMPUTE_FILE = env_bool("USE_PRECOMPUTE_FILE", True)
POOL_PATH = str(os.environ["POOL_PATH"]) if os.environ.get("POOL_PATH") else None
DATASET = str(os.environ["DATASET"]) if os.environ.get("DATASET") else "unknown" # e.g. BioASQ-training14b, PubMedQA-oracle, PubMedQA-rag
SPLIT = str(os.environ["SPLIT"]) if os.environ.get("SPLIT") else "test"

print(f"{DEBUG_N=}")
print(f"{START_IDX=}")
print(f"{END_IDX=}")
print(f"{USE_PRECOMPUTE_FILE=}")
print(f"{POOL_PATH=}")
print(f"{DATASET=}")
print(f"{SPLIT=}")



#----------------#
# Context mode (read first: it decides whether the reranker is needed at all)
MODE_CONTEXT_ASSEMBLING = str(os.environ["MODE_CONTEXT_ASSEMBLING"]) if os.environ.get("MODE_CONTEXT_ASSEMBLING") else "reranked"
# reranked (reranker top-k) | full (all candidates) | gold (top-k by gold label, BioASQ only)
# | random (k random candidates) | none (no context, closed-book)
if MODE_CONTEXT_ASSEMBLING not in VALID_MODES:
    raise ValueError(f"MODE_CONTEXT_ASSEMBLING must be one of {VALID_MODES}, got '{MODE_CONTEXT_ASSEMBLING}'")
RANDOM_SEED = int(os.environ["RANDOM_SEED"]) if os.environ.get("RANDOM_SEED") else 42  # mode=random only
print(f"{MODE_CONTEXT_ASSEMBLING=}")
print(f"{RANDOM_SEED=}")

MODEL_NAME_RERANKER = str(os.environ["MODEL_NAME_RERANKER"]) if os.environ.get("MODEL_NAME_RERANKER") else None
TEST_RERANKER = env_bool("TEST_RERANKER", False)
OUTPUT_DIR_RERANKER_RESULT = str(os.environ["OUTPUT_DIR_RERANKER_RESULT"]) if os.environ.get("OUTPUT_DIR_RERANKER_RESULT") else None
# The reranker runs if its ranking is used for the context, or if its metrics are asked for.
RUN_RERANKER = MODE_CONTEXT_ASSEMBLING == "reranked" or TEST_RERANKER

print(f"{TEST_RERANKER=}")
print(f"{OUTPUT_DIR_RERANKER_RESULT=}")
print(f"{MODEL_NAME_RERANKER=}")
print(f"{RUN_RERANKER=}")

modelName = MODEL_NAME_RERANKER

test_pool_path = POOL_PATH

if USE_PRECOMPUTE_FILE: # this default to true if not provided
    print("Pre-computed pools found. Loading from JSON files...")
    
    with open(test_pool_path, "r", encoding="utf-8") as test_p_json:
        test_pool = json.load(test_p_json)

def resolve_slice(pool_size: int, start_idx, end_idx, debug_n) -> tuple[int, int]:
    """
    Returns the (start, end) range of the pool to process, as in pool[start:end].
    - nothing set            -> whole pool
    - START_IDX / END_IDX    -> that range (END_IDX exclusive); must lie within the pool
    - DEBUG_N                -> DEBUG_N queries starting at START_IDX (clipped to the pool end,
                                like the old pool[:DEBUG_N]); cannot be combined with END_IDX
    """
    if debug_n is not None and end_idx is not None:
        raise ValueError("Set either DEBUG_N or END_IDX, not both.")
    start = 0 if start_idx is None else start_idx
    if debug_n is not None:
        end = min(start + debug_n, pool_size)
    else:
        end = pool_size if end_idx is None else end_idx
    if not (0 <= start < end <= pool_size):
        raise ValueError(f"Invalid query range [{start}:{end}] for a pool of {pool_size} queries.")
    return start, end

POOL_SIZE = len(test_pool)
SLICE_START, SLICE_END = resolve_slice(POOL_SIZE, START_IDX, END_IDX, DEBUG_N)
IS_SHARD = (SLICE_START, SLICE_END) != (0, POOL_SIZE)
# Tag added to result filenames when only part of the pool is processed, e.g. "_q0-1083".
SHARD_TAG = f"_q{SLICE_START}-{SLICE_END}" if IS_SHARD else ""
print(f"Processing queries [{SLICE_START}:{SLICE_END}] out of {POOL_SIZE}")

pool_slice = test_pool[SLICE_START:SLICE_END]

# Saved in every result file, so shards can be checked and merged later.
slice_metadata = {
    "dataset": DATASET,
    "split": SPLIT,
    "pool_path": POOL_PATH,
    "pool_size": POOL_SIZE,
    "start_idx": SLICE_START,
    "end_idx": SLICE_END,
}

# gold mode needs real relevance labels: PubMedQA pools have relevance_score 0.0 everywhere,
# so "gold" would silently be the original sentence order.
if MODE_CONTEXT_ASSEMBLING == "gold" and not any(
    c['relevance_score'] > 0 for entry in pool_slice for c in entry['candidates']
):
    raise ValueError("mode=gold needs relevance labels, but every relevance_score in this pool is 0 "
                     "(PubMedQA pools have no sentence-level labels). Use gold on BioASQ only.")

#----------------#
# Reranking part

scoreTest = None  # reranker output, only used for the context in mode=reranked
if RUN_RERANKER:
    print("starting reranking part")
    if modelName is None:
        raise ValueError("MODEL_NAME_RERANKER must be set when the reranker is used.")

    model, tokenizer = load_reranker(model_path_or_name=modelName)

    queries = [pool_slice[i]['query'] for i in range(len(pool_slice))]
    candidates_list = [pool_slice[i]['candidates'] for i in range(len(pool_slice))]

    scoreTest = []
    metadataTest = []
    for q, cand in tqdm(zip(queries, candidates_list), total=len(queries), desc="Reranking"):
        ranked, meta = rerank(query=q, candidates=cand, model=model, tokenizer=tokenizer)
        scoreTest.append(ranked)
        metadataTest.append(meta)

    k_values=[5,10,15,20] # those are for NDCG@k, P@k, R@k et F1@k, not for the number of sentence included
    output_dir=OUTPUT_DIR_RERANKER_RESULT

    # this default to FALSE if not provided
    # since some ds do not have a relevance score, we can't always test on it
    # only bioASQ has a relevance score, PubMedQA does NOT
    if TEST_RERANKER: 
        thresholds_to_test = [0.3, 0.5, 0.7] 
        for threshold in thresholds_to_test: 
            metrics = evaluate_reranker_dataset(
                scoreTest, metadataTest,
                threshold=threshold,
                k_values=k_values
            )
            save_results_reranker(
                scored=scoreTest,
                metadata=metadataTest,
                metrics=metrics,
                model_path_or_name=modelName,
                threshold=threshold,
                k_values=k_values,
                output_dir=output_dir,
                query_ids=[entry['id'] for entry in pool_slice],
                run_metadata=slice_metadata,
                filename_suffix=SHARD_TAG
            )

    del model, tokenizer # this is only for the reranker
    torch.cuda.empty_cache()
else:
    print(f"Reranker skipped (mode={MODE_CONTEXT_ASSEMBLING} does not use it, TEST_RERANKER=false)")

#--------------#
# gen part
print("starting gen part")

MODEL_NAME_GEN = str(os.environ["MODEL_NAME_GEN"]) if os.environ.get("MODEL_NAME_GEN") else "stanford-crfm/BioMedLM"
MAX_NEW_TOKEN = int(os.environ["MAX_NEW_TOKEN"]) if os.environ.get("MAX_NEW_TOKEN") else 100
MAX_CONTEXT_TOKEN = int(os.environ["MAX_CONTEXT_TOKEN"]) if os.environ.get("MAX_CONTEXT_TOKEN") else 1024
PROMPT_TEMPLATE = str(os.environ["PROMPT_TEMPLATE"]) if os.environ.get("PROMPT_TEMPLATE") else "Context: {context}\nQuestion: {query}\nAnswer:"
# Used instead of PROMPT_TEMPLATE in mode=none (no "Context:" line at all).
PROMPT_TEMPLATE_NO_CONTEXT = str(os.environ["PROMPT_TEMPLATE_NO_CONTEXT"]) if os.environ.get("PROMPT_TEMPLATE_NO_CONTEXT") else "Question: {query}\nAnswer:"
REPETITION_PENALTY = float(os.environ["REPETITION_PENALTY"]) if os.environ.get("REPETITION_PENALTY") else 1.2
USE_NEWLINE_STOP = env_bool("USE_NEWLINE_STOP", True)
BATCH_SIZE_GEN = int(os.environ["BATCH_SIZE_GEN"]) if os.environ.get("BATCH_SIZE_GEN") else 4
BERTSCORE_MODEL_ROBERTA = str(os.environ["BERTSCORE_MODEL_ROBERTA"]) if os.environ.get("BERTSCORE_MODEL_ROBERTA") else "roberta-large"
BERTSCORE_MODEL_BIOMEDICAL = str(os.environ["BERTSCORE_MODEL_BIOMEDICAL"]) if os.environ.get("BERTSCORE_MODEL_BIOMEDICAL") else "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
OUTPUT_DIR_GEN = str(os.environ["OUTPUT_DIR_GEN"]) if os.environ.get("OUTPUT_DIR_GEN") else "result/TestOraclePubMedQA"
# Instruction-tuned generators (see models/generators.py): chat-formatted prompt, bfloat16 weights.
# Defaults come from the generator's profile; BioMedLM keeps the plain prompt above and float16.
GEN_PROFILE = generator_profile(MODEL_NAME_GEN)
USE_CHAT_TEMPLATE = env_bool("USE_CHAT_TEMPLATE", GEN_PROFILE["chat"])
GEN_DTYPE = str(os.environ["GEN_DTYPE"]) if os.environ.get("GEN_DTYPE") else GEN_PROFILE["dtype"]
# Chat prompts: system message (instructions) + user message (context and question).
# PROMPT_TEMPLATE / PROMPT_TEMPLATE_NO_CONTEXT are not used in chat mode.
CHAT_SYSTEM_PROMPT = os.environ.get("CHAT_SYSTEM_PROMPT") or SYSTEM_PROMPT
CHAT_SYSTEM_PROMPT_NO_CONTEXT = os.environ.get("CHAT_SYSTEM_PROMPT_NO_CONTEXT") or SYSTEM_PROMPT_NO_CONTEXT
CHAT_USER_TEMPLATE = os.environ.get("CHAT_USER_TEMPLATE") or USER_TEMPLATE
CHAT_USER_TEMPLATE_NO_CONTEXT = os.environ.get("CHAT_USER_TEMPLATE_NO_CONTEXT") or USER_TEMPLATE_NO_CONTEXT

print(MODEL_NAME_GEN)
print(MODE_CONTEXT_ASSEMBLING)
print(MAX_NEW_TOKEN)
print(MAX_CONTEXT_TOKEN)
print(PROMPT_TEMPLATE)
print(PROMPT_TEMPLATE_NO_CONTEXT)
print(REPETITION_PENALTY)
print(USE_NEWLINE_STOP)
print(BATCH_SIZE_GEN)
print(BERTSCORE_MODEL_ROBERTA)
print(BERTSCORE_MODEL_BIOMEDICAL)
print(OUTPUT_DIR_GEN)
print(f"{USE_CHAT_TEMPLATE=}")
print(f"{GEN_DTYPE=}")
if USE_CHAT_TEMPLATE:
    print(f"{CHAT_SYSTEM_PROMPT=}")
    print(f"{CHAT_SYSTEM_PROMPT_NO_CONTEXT=}")
    print(f"{CHAT_USER_TEMPLATE=}")
    print(f"{CHAT_USER_TEMPLATE_NO_CONTEXT=}")

modelGenName = MODEL_NAME_GEN 
# default stanford-crfm/BioMedLM
modeContextAssembling = MODE_CONTEXT_ASSEMBLING  
# reranked / gold / random use the top-k sentences (k in top_k_values_to_test),
# full uses all of the abstracts as context, none uses no context. Default reranked
maxNewToken = MAX_NEW_TOKEN # token reserved, out of 1024, for generation
maxContextToken = MAX_CONTEXT_TOKEN-maxNewToken # the leftover token can be used for context. 
# the default 1024 for BioMedLM, but can be adjusted if using other model. 
promptTemplate = PROMPT_TEMPLATE_NO_CONTEXT if modeContextAssembling == "none" else PROMPT_TEMPLATE
repetitionPenalty=REPETITION_PENALTY # this penalize the LM for getting stuck in a loop of the exact same sentence. 
# This is likely to happen in greedy decoding setup, since there's no variability. 
useNewlineStop = USE_NEWLINE_STOP # default to true
batchSizeGen = BATCH_SIZE_GEN
bertscoreModelRoberta = BERTSCORE_MODEL_ROBERTA
bertscoreModelBiomedical = BERTSCORE_MODEL_BIOMEDICAL
outputDirGen = OUTPUT_DIR_GEN

modelGen, tokenGen = load_genLM(model_path_or_name=modelGenName, torch_dtype=getattr(torch, GEN_DTYPE))

promptRenderer = None  # plain prompt_template.format (BioMedLM)
systemPrompt = None
if USE_CHAT_TEMPLATE:
    systemPrompt = CHAT_SYSTEM_PROMPT_NO_CONTEXT if modeContextAssembling == "none" else CHAT_SYSTEM_PROMPT
    promptTemplate = CHAT_USER_TEMPLATE_NO_CONTEXT if modeContextAssembling == "none" else CHAT_USER_TEMPLATE
    promptRenderer = chat_renderer(tokenGen, systemPrompt, promptTemplate)
    print("Example prompt:\n" + promptRenderer("<context>", "<question>"))

if modeContextAssembling in TOP_K_MODES:
    top_k_values_to_test = [1,2,3,5] # this is for the number of sentence to include
    # TODO ^ this needs to be aligned with the paper
else:
    top_k_values_to_test = [0] # full / none: k does not apply

for top_k in top_k_values_to_test:
    contexts = assemble_context_dataset(
        pool=pool_slice,
        scored_list=scoreTest,
        abstracts=None,
        tokenizer=tokenGen,
        mode=modeContextAssembling,
        top_k=top_k,
        max_context_tokens=maxContextToken,
        prompt_template=promptTemplate,
        random_seed=RANDOM_SEED,
        prompt_renderer=promptRenderer
    )

    generated_sets = generate_dataset_batch(
        contexts=contexts,
        model=modelGen,
        tokenizer=tokenGen,
        max_new_tokens=maxNewToken,
        repetition_penalty=repetitionPenalty,
        use_newline_stop=useNewlineStop,
        batch_size=batchSizeGen,
        add_special_tokens=not USE_CHAT_TEMPLATE  # the chat template already adds them
    )

    per_query_results, averaged = evaluate_generation_dataset(
        generation_results=generated_sets,
        bertscore_model_roberta=bertscoreModelRoberta,
        bertscore_model_biomedical=bertscoreModelBiomedical
    )

    generationMetadata = {
        "modelGenName": modelGenName,
        "modeContextAssembling": modeContextAssembling,
        "topk": top_k,
        "max_new_token": maxNewToken,
        "maxContextToken": maxContextToken,
        "prompt_template": promptTemplate,
        "repetition_penalty": repetitionPenalty,
        "bertscore_model_roberta": bertscoreModelRoberta,
        "bertscore_model_biomedical": bertscoreModelBiomedical,
        "use_newline_stop": useNewlineStop,
        "batch_size": batchSizeGen,
        "gen_dtype": GEN_DTYPE,
        "use_chat_template": USE_CHAT_TEMPLATE,
    }
    if USE_CHAT_TEMPLATE:
        # prompt_template above is then the user message; the system message holds the instructions.
        # answer_instruction is the part of it that score_decisions.py swaps for a yes/no instruction.
        generationMetadata["system_prompt"] = systemPrompt
        generationMetadata["answer_instruction"] = ANSWER_INSTRUCTION
    if modeContextAssembling == "random":
        generationMetadata["random_seed"] = RANDOM_SEED

    metadataPipeline = {
        **slice_metadata,  # dataset, split, pool_path, pool_size, start_idx, end_idx
        "debug_n": DEBUG_N,
        "n_queries": len(pool_slice),
        "rerankingMetadata": {
            # only the reranked mode uses the reranker output for the context
            "modelReranker": modelName if modeContextAssembling == "reranked" else None,
        },
        "generationMetadata": generationMetadata
    }

    save_result_generation(
        per_query_results=per_query_results,
        averaged=averaged,
        metadata=metadataPipeline,
        model_path_or_name=modelGenName,
        output_dir=outputDirGen,
        filename_suffix=SHARD_TAG
    )
