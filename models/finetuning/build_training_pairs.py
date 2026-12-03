import sys
sys.path.append('../../')

from data.load_dataset import load_bioASQ, build_candidate_pool_bioASQ
from models.load_reranker import load_reranker
from pprint import pp
import os
import json
from tqdm import tqdm
from models.finetuning.finetune_utils import score_pool, build_pairs_from_scored_pool
import os



USE_PRECOMPUTE_FILE = True
DEBUG_N = int(os.environ["DEBUG_N"]) if os.environ.get("DEBUG_N") else None

debug = f"""
USE_PRECOMPUTE_FILE = {USE_PRECOMPUTE_FILE}
DEBUG_N = {DEBUG_N}
"""
print(debug)

abstracts_path = "../../data/BioASQ-training14b/abstract_list_tokenized.json"
bioasq_path='../../data/BioASQ-training14b/training14b.json'
modelName = "ncbi/MedCPT-Cross-Encoder"
min_lcs_words = 5


train_dataset, val_dataset, test_dataset, abstracts = load_bioASQ(
    abstracts_path=abstracts_path,
    bioasq_path=bioasq_path,
    train_ratio=0.8,
    val_ratio=0.1,
    test_ratio=0.1
)


train_pool_path = "../../evaluation/train_pool.json"
test_pool_path = "../../evaluation/test_pool.json"
val_pool_path = "../../evaluation/val_pool.json"

# Check if the test pool file already exists
# this quickly takes a lot of time to run, so I dump it for ease of use since I tend to work pretty iteratively. 
if USE_PRECOMPUTE_FILE:
    print("Pre-computed pools found. Loading from JSON files...")
    
    with open(train_pool_path, "r", encoding="utf-8") as train_p_json:
        train_pool = json.load(train_p_json)
        
    with open(test_pool_path, "r", encoding="utf-8") as test_p_json:
        test_pool = json.load(test_p_json)
    
        
    with open(val_pool_path, "r", encoding="utf-8") as val_p_json:
        val_pool = json.load(val_p_json)

else:
    print("Pre-computed pools not found. Building pools...")
    
    # Build the pools
    train_pool = [build_candidate_pool_bioASQ(entry, abstracts, min_lcs_words) for entry in tqdm(train_dataset, desc="Building train pool")]
    test_pool = [build_candidate_pool_bioASQ(entry, abstracts, min_lcs_words) for entry in tqdm(test_dataset, desc="Building test pool")]
    val_pool = [build_candidate_pool_bioASQ(entry, abstracts, min_lcs_words) for entry in tqdm(val_dataset, desc="Building val pool")]
    
    print("Saving built pools to JSON files...")
    
    # Dump the pools for later use
    with open(train_pool_path, "w", encoding="utf-8") as train_p_json:
        json.dump(train_pool, train_p_json, ensure_ascii=False, indent=4)
        
    with open(test_pool_path, "w", encoding="utf-8") as test_p_json:
        json.dump(test_pool, test_p_json, ensure_ascii=False, indent=4)
        
    with open(val_pool_path, "w", encoding="utf-8") as val_p_json:
        json.dump(val_pool, val_p_json, ensure_ascii=False, indent=4)

# DEBUG_N = int(len(train_pool) /20) # test with 5% of training set

pool_slice = train_pool if DEBUG_N is None else train_pool[:DEBUG_N]

model, tokenizer = load_reranker(
    model_path_or_name=modelName
)



#----------- Score every train candidate once with the pretrained model ----------------
# This cache is what hp_search.py samples pairs from: any data recipe
# (threshold, margins, hard / random negatives, max positives) can be built
# from it in seconds, without another model pass.
scored_pool_path = "scored_train_pool.json"
scoring_batch_size = 64

scored_pool = score_pool(
    pool=pool_slice,
    model=model,
    tokenizer=tokenizer,
    batch_size=scoring_batch_size
)

with open(scored_pool_path, 'w', encoding='utf-8') as f:
    json.dump(scored_pool, f, ensure_ascii=False)
print(f"Scored pool saved to {scored_pool_path} ({len(scored_pool)} queries)")


#----------- Pairs for the current recipe (used by do_finetuning.py) ----------------
threshold = 0.5
upper_margin = 0.2
lower_margin = 0.1
max_positives_per_query=10
n_random_negatives = 3
n_hard_negatives = 2
seed = 0

all_training_pairs, pair_stats = build_pairs_from_scored_pool(
    scored_pool,
    seed=seed,
    threshold=threshold,
    upper_margin=upper_margin,
    lower_margin=lower_margin,
    max_positives_per_query=max_positives_per_query,
    n_hard_negatives=n_hard_negatives,
    n_random_negatives=n_random_negatives
)

print(f"Total training pairs: {pair_stats['n_pairs']}")
print(f"Queries contributing zero pairs: {pair_stats['n_queries_zero_pairs']}/{pair_stats['n_queries']}")

with open('all_training_pairs.json', 'w', encoding='utf-8') as f:
    json.dump(all_training_pairs, f, ensure_ascii=False, indent=2)
