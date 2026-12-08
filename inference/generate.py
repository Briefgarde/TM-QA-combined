import torch
from tqdm import tqdm
import time

import string
from rouge_score import rouge_scorer
from bert_score import score as bert_score_fn
import numpy as np

# this is needed for register_bertscore_model
import sys
import bert_score.utils as bert_score_utils
from transformers import AutoTokenizer, StoppingCriteria, StoppingCriteriaList

# OLD (deprecated): token-ID based newline stopping.
# Problems:
#   - only checked row 0 of the batch (input_ids[0, -1]) and returned a single bool,
#     so in generate_dataset_batch the WHOLE batch stopped as soon as sample 0 emitted
#     a newline -> other samples were truncated.
#   - tokenizer-dependent: misses merged tokens like ".\n" (BPE tokenizers), and with
#     SentencePiece tokenizers (Llama-2, Mistral) encode("\n") also yields the bare
#     space token "▁", which would stop on ordinary spaces.
# Replaced by stop_strings (see _newline_stop_kwargs / _cut_at_newline below).
#
# class NewlineStoppingCriteria(StoppingCriteria):
#     """Stops generation when a newline token is produced."""
#     def __init__(self, newline_token_ids: list[int]):
#         self.newline_token_ids = set(newline_token_ids)
#
#     def __call__(self, input_ids, scores, **kwargs):
#         return input_ids[0, -1].item() in self.newline_token_ids


def _newline_stop_kwargs(tokenizer) -> dict:
    """
    model.generate() kwargs that stop each sequence (per row, batch-safe) as soon
    as its decoded text contains a newline. Works for any tokenizer, including
    tokens that merge the newline with other characters (e.g. ".\\n").
    """
    return {'stop_strings': ["\n"], 'tokenizer': tokenizer}


def _cut_at_newline(text: str) -> str:
    """
    Keeps only the text before the first newline. Needed with stop_strings because
    the token that triggered the stop may carry characters after the newline.
    """
    return text.split("\n", 1)[0].strip()


def generate(
    context_entry: dict,
    model,
    tokenizer,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    use_newline_stop: bool = True,
    stopping_criteria:StoppingCriteriaList=None,
) -> dict:
    """
    Generates an answer for a single context entry using greedy decoding.

    Args:
        context_entry      : Single output from assemble_context(), carrying
                             id, query, answer, prompt.
        model              : Loaded causal LM.
        tokenizer          : Associated tokenizer.
        max_new_tokens     : Maximum number of tokens to generate.
        repetition_penalty : Penalty applied to already-seen tokens to reduce
                             repetition loops.
        use_newline_stop   : If True, stops generation at the first newline token.

    Returns:
        Dict with keys:
            'id'              : Query ID.
            'query'           : Query string.
            'answer'          : Gold answer.
            'generated'       : Generated answer string.
            'prompt_tokens'   : Number of tokens in the prompt.
            'generated_tokens': Number of tokens generated.
    """
    prompt = context_entry['prompt']

    # OLD (deprecated): token-ID newline stopping, see NewlineStoppingCriteria above.
    # if use_newline_stop and stopping_criteria is None:
    #     newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    #     newline_ids += tokenizer.encode("\n\n", add_special_tokens=False)
    #     stopping_criteria = StoppingCriteriaList([
    #         NewlineStoppingCriteria(newline_ids)
    #     ])

    #timing including tokenizing the prompt and generation
    start = time.perf_counter()

    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=tokenizer.model_max_length
    ).to(model.device)


    # OLD (deprecated):
    # if use_newline_stop:
    #     with torch.no_grad():
    #         output_ids = model.generate(
    #             **inputs,
    #             max_new_tokens=max_new_tokens,
    #             do_sample=False,
    #             repetition_penalty=repetition_penalty,
    #             pad_token_id=tokenizer.eos_token_id,
    #             stopping_criteria=stopping_criteria
    #         )
    # else:
    #     with torch.no_grad():
    #         output_ids = model.generate(
    #             **inputs,
    #             max_new_tokens=max_new_tokens,
    #             do_sample=False,
    #             repetition_penalty=repetition_penalty,
    #             pad_token_id=tokenizer.eos_token_id,
    #         )
    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    if use_newline_stop:
        generate_kwargs.update(_newline_stop_kwargs(tokenizer))
    if stopping_criteria is not None:  # custom criteria still supported
        generate_kwargs['stopping_criteria'] = stopping_criteria

    with torch.no_grad():
        output_ids = model.generate(**generate_kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000

    prompt_length = inputs['input_ids'].shape[1]
    generated_ids = output_ids[0][prompt_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    if use_newline_stop:
        generated_text = _cut_at_newline(generated_text)

    return {
        'id': context_entry['id'],
        'query': context_entry['query'],
        'answer': context_entry['answer'],
        'generated': generated_text,
        'prompt_tokens': prompt_length,
        'generated_tokens': len(generated_ids),
        'generation_time_ms': elapsed_ms,
    }

def generatewithLogitScoring(
    context_entry: dict,
    model,
    tokenizer,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    use_newline_stop: bool = True,
    stopping_criteria: StoppingCriteriaList = None,
    score_decision: bool = False,
    decision_token_ids: dict = None
) -> dict:
    """
    Generates an answer for a single context entry using greedy decoding.
    Optionally scores yes/no/maybe token likelihoods at the answer position.

    Args:
        context_entry      : Single output from assemble_context(), carrying
                             id, query, answer, prompt.
        model              : Loaded causal LM.
        tokenizer          : Associated tokenizer.
        max_new_tokens     : Maximum number of tokens to generate.
        repetition_penalty : Penalty applied to already-seen tokens to reduce
                             repetition loops.
        use_newline_stop   : If True, stops generation at the first newline token.
        stopping_criteria  : Pre-built StoppingCriteriaList. Built internally if
                             use_newline_stop is True and this is None.
        score_decision     : If True, scores yes/no/maybe likelihoods at the
                             first generated token position.
        decision_token_ids : Dict mapping label strings to token IDs, e.g.
                             {"yes": id, "no": id, "maybe": id}.
                             Required if score_decision is True.

    Returns:
        Dict with keys:
            'id'                : Query ID.
            'query'             : Query string.
            'answer'            : Gold answer.
            'generated'         : Generated answer string.
            'prompt_tokens'     : Number of tokens in the prompt.
            'generated_tokens'  : Number of tokens generated.
            'generation_time_ms': Wall-clock time in ms.
            'final_decision'    : Gold final_decision label if present in
                                  context_entry, else None.
            'predicted_decision': Predicted label string if score_decision,
                                  else None.
            'decision_scores'   : Normalized likelihood dict if score_decision,
                                  else None.
    """
    if score_decision and decision_token_ids is None:
        raise ValueError("decision_token_ids must be provided when score_decision is True.")

    prompt = context_entry['prompt']

    # OLD (deprecated): token-ID newline stopping, see NewlineStoppingCriteria above.
    # if use_newline_stop and stopping_criteria is None:
    #     newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    #     newline_ids += tokenizer.encode("\n\n", add_special_tokens=False)
    #     stopping_criteria = StoppingCriteriaList([
    #         NewlineStoppingCriteria(newline_ids)
    #     ])

    start = time.perf_counter()

    inputs = tokenizer(
        prompt,
        return_tensors='pt',
        truncation=True,
        max_length=tokenizer.model_max_length
    ).to(model.device)

    prompt_length = inputs['input_ids'].shape[1]

    # Score decision likelihoods at the first generated token position
    predicted_decision = None
    decision_scores = None
    if score_decision:
        with torch.no_grad():
            logits = model(**inputs).logits
        first_token_logits = logits[0, -1, :]
        label_ids = torch.tensor(
            list(decision_token_ids.values()),
            dtype=torch.long,
            device=model.device
        )
        label_logits = first_token_logits[label_ids]
        label_probs = torch.softmax(label_logits, dim=0).tolist()
        labels = list(decision_token_ids.keys())
        decision_scores = dict(zip(labels, label_probs))
        predicted_decision = labels[label_probs.index(max(label_probs))]

    # Full generation
    generate_kwargs = dict(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.eos_token_id,
    )
    # OLD (deprecated):
    # if use_newline_stop:
    #     generate_kwargs['stopping_criteria'] = stopping_criteria
    if use_newline_stop:
        generate_kwargs.update(_newline_stop_kwargs(tokenizer))
    if stopping_criteria is not None:  # custom criteria still supported
        generate_kwargs['stopping_criteria'] = stopping_criteria

    with torch.no_grad():
        output_ids = model.generate(**generate_kwargs)

    elapsed_ms = (time.perf_counter() - start) * 1000

    generated_ids = output_ids[0][prompt_length:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    if use_newline_stop:
        generated_text = _cut_at_newline(generated_text)

    return {
        'id': context_entry['id'],
        'query': context_entry['query'],
        'answer': context_entry['answer'],
        'generated': generated_text,
        'prompt_tokens': prompt_length,
        'generated_tokens': len(generated_ids),
        'generation_time_ms': elapsed_ms,
        'final_decision': context_entry.get('final_decision', None),
        'predicted_decision': predicted_decision,
        'decision_scores': decision_scores,
    }


def generate_dataset(
    contexts: list[dict],
    model,
    tokenizer,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    use_newline_stop: bool = True
) -> list[dict]:
    """
    Generates answers for the full context dataset.

    Args:
        contexts           : Output of assemble_context_dataset().
        model              : Loaded causal LM.
        tokenizer          : Associated tokenizer.
        max_new_tokens     : Maximum number of tokens to generate.
        repetition_penalty : Penalty applied to already-seen tokens.
        use_newline_stop   : If True, stops generation at the first newline token.

    Returns:
        List of generation result dicts, one per query, in the same order as contexts.
    """
    stopping_criteria = None
    # OLD (deprecated): newline stopping is now handled inside generate() via stop_strings.
    # if use_newline_stop:
    #     newline_ids = tokenizer.encode("\n", add_special_tokens=False)
    #     newline_ids += tokenizer.encode("\n\n", add_special_tokens=False)
    #     stopping_criteria = StoppingCriteriaList([
    #         NewlineStoppingCriteria(newline_ids)
    #     ])
    results = []
    for entry in tqdm(contexts, desc="Generating answers"):
        results.append(generate(
            context_entry=entry,
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            use_newline_stop=use_newline_stop,
            stopping_criteria=stopping_criteria
        ))
    return results


def generate_dataset_batch(
    contexts: list[dict],
    model,
    tokenizer,
    max_new_tokens: int = 256,
    repetition_penalty: float = 1.2,
    use_newline_stop: bool = True,
    batch_size: int = 8,
    add_special_tokens: bool = True,
) -> list[dict]:
    """
    Greedy generation over the dataset, in left-padded batches.

    add_special_tokens : False for prompts rendered with a chat template, which already contain
                         the model's special tokens (Gemma's <bos> would be doubled otherwise).
                         No effect for BioMedLM (its tokenizer adds no special token).
    """
    original_padding_side = tokenizer.padding_side

    # Truncation limit: some tokenizers report a placeholder model_max_length (MedGemma: 1e30, which
    # overflows the tokenizer backend); cap it at the model's context length. Prompts are already
    # built within the MAX_CONTEXT_TOKEN budget, so this never truncates in practice.
    text_cfg = model.config.get_text_config()
    model_len = getattr(text_cfg, "n_positions", None) or getattr(text_cfg, "max_position_embeddings", None)
    max_length = min(tokenizer.model_max_length, model_len) if model_len else tokenizer.model_max_length

    # Tokens that can end a row: the pad token (filled in after a row has finished) and every
    # end-of-sequence id of the model (instruction-tuned models stop on an end-of-turn token,
    # e.g. <|im_end|> for Qwen, <end_of_turn> for Gemma, which differ from tokenizer.eos_token).
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    end_ids = torch.tensor(sorted({i for i in [tokenizer.pad_token_id, tokenizer.eos_token_id, *eos] if i is not None}))

    # Some instruction-tuned models ship a sampling config (Qwen: temperature 0.7, top_p 0.8,
    # top_k 20, repetition_penalty 1.05). Generation here is greedy: clear the sampling settings
    # so the run is deterministic and transformers does not warn about unused flags.
    greedy_overrides = {}
    if getattr(model.generation_config, "do_sample", False):
        greedy_overrides = dict(temperature=None, top_p=None, top_k=None)
    tokenizer.padding_side = 'left'

    # OLD (deprecated): stopped the whole batch when row 0 hit a newline.
    # stopping_criteria = None
    # if use_newline_stop:
    #     newline_ids  = tokenizer.encode("\n",   add_special_tokens=False)
    #     newline_ids += tokenizer.encode("\n\n", add_special_tokens=False)
    #     stopping_criteria = StoppingCriteriaList([NewlineStoppingCriteria(newline_ids)])

    results = [None] * len(contexts)

    for batch_start in tqdm(range(0, len(contexts), batch_size), desc="Generating answers"):
        batch = contexts[batch_start : batch_start + batch_size]

        prompts = [entry['prompt'] for entry in batch]

        start = time.perf_counter()

        inputs = tokenizer(
            prompts,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=add_special_tokens,
        ).to(model.device)

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            # BioMedLM: pad_token == eos_token (set in load_genLM), as before
            pad_token_id=tokenizer.pad_token_id,
            **greedy_overrides,
        )
        # OLD (deprecated):
        # if use_newline_stop:
        #     generate_kwargs['stopping_criteria'] = stopping_criteria
        if use_newline_stop:
            # stop_strings is evaluated per row: finished rows get padded,
            # the others keep generating.
            generate_kwargs.update(_newline_stop_kwargs(tokenizer))

        with torch.no_grad():
            output_ids = model.generate(**generate_kwargs)

        elapsed_ms = (time.perf_counter() - start) * 1000

        # prompt_lengths derived from attention_mask to account for left-padding
        prompt_lengths = inputs['attention_mask'].sum(dim=1).tolist()

        for i, entry in enumerate(batch):
            prompt_len    = int(prompt_lengths[i])
            # output_ids shape: (batch_size, padded_input_len + max_new_tokens)
            # the full sequence begins with left-padding, then the prompt, then generated tokens
            # the prompt ends at position: output_ids.shape[1] - max_new_tokens (roughly),
            # but more precisely we recover it from the input tensor length + generation offset
            padded_input_len   = inputs['input_ids'].shape[1]
            generated_ids      = output_ids[i][padded_input_len:]
            # strip trailing pad / end-of-sequence tokens (after the row stopped)
            non_pad_mask       = ~torch.isin(generated_ids, end_ids.to(generated_ids.device))
            if non_pad_mask.any():
                last_real      = non_pad_mask.nonzero(as_tuple=False)[-1].item()
                generated_ids  = generated_ids[:last_real + 1]

            generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
            if use_newline_stop:
                generated_text = _cut_at_newline(generated_text)

            results[batch_start + i] = {
                'id'              : entry['id'],
                'query'           : entry['query'],
                'prompt'          : entry['prompt'],
                'answer'          : entry['answer'],
                'generated'       : generated_text,
                'prompt_tokens'   : prompt_len,
                'generated_tokens': len(generated_ids),
                'generation_time_ms': elapsed_ms / len(batch),
            }

    tokenizer.padding_side = original_padding_side
    return results



def normalize_text(text: str) -> list[str]:
    """
    Lowercases, strips punctuation, and splits into words.
    Used for EM and token-level F1.
    """
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return text.split()


def compute_em(generated: str, gold: str) -> float:
    return float(normalize_text(generated) == normalize_text(gold))


def compute_token_f1(generated: str, gold: str) -> float:
    generated_tokens = normalize_text(generated)
    gold_tokens = normalize_text(gold)

    if not generated_tokens or not gold_tokens:
        return 0.0

    generated_counts = {}
    for t in generated_tokens:
        generated_counts[t] = generated_counts.get(t, 0) + 1

    gold_counts = {}
    for t in gold_tokens:
        gold_counts[t] = gold_counts.get(t, 0) + 1

    overlap = sum(min(generated_counts.get(t, 0), gold_counts[t]) for t in gold_counts)

    if overlap == 0:
        return 0.0

    precision = overlap / len(generated_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def evaluate_generation(
    generation_entry: dict,
    rouge_scorer_obj,
    bertscore_results: dict,
    entry_index: int
) -> dict:
    """
    Evaluates a single generation result.

    Args:
        generation_entry  : Single output from generate(), carrying id, query,
                            answer, generated, prompt_tokens, generated_tokens.
        rouge_scorer_obj  : Instantiated rouge_score.rouge_scorer.RougeScorer.
        bertscore_results : Precomputed BertScore results dict for the full dataset,
                            keyed by index. BertScore is computed in batch at dataset
                            level for efficiency.
        entry_index       : Index of this entry in the dataset, used to fetch
                            the correct BertScore from bertscore_results.

    Returns:
        Dict of metric names to float values, plus context metadata.
    """
    generated = generation_entry['generated']
    gold = generation_entry['answer']

    # BioASQ ideal_answer is a list, take the first element
    # normally this shouldn't be needed, I've flattened it earlier. 
    if isinstance(gold, list):
        gold = gold[0]

    rouge_scores = rouge_scorer_obj.score(gold, generated)

    results = {
        'id': generation_entry['id'],
        'query': generation_entry['query'],
        'prompt' : generation_entry['prompt'],
        'generated' : generated,
        'answer' : gold,
        'EM': compute_em(generated, gold),
        'F1': compute_token_f1(generated, gold),
        'ROUGE-1': rouge_scores['rouge1'].fmeasure,
        'ROUGE-2': rouge_scores['rouge2'].fmeasure,
        'ROUGE-L': rouge_scores['rougeL'].fmeasure,
        'BertScore_roberta_P': bertscore_results['roberta']['P'][entry_index],
        'BertScore_roberta_R': bertscore_results['roberta']['R'][entry_index],
        'BertScore_roberta_F1': bertscore_results['roberta']['F1'][entry_index],
        'BertScore_biomedical_P': bertscore_results['biomedical']['P'][entry_index],
        'BertScore_biomedical_R': bertscore_results['biomedical']['R'][entry_index],
        'BertScore_biomedical_F1': bertscore_results['biomedical']['F1'][entry_index],
        'prompt_tokens': generation_entry['prompt_tokens'],
        'generated_tokens': generation_entry['generated_tokens'],
        'generation_time_ms': generation_entry['generation_time_ms']
    }

    return results

#this is a monkey patch for something that kept throwing an overflow error
def register_bertscore_model(model_name: str, num_layers: int = 12, max_length: int = 512) -> None:
    """
    Registers an unsupported model in bert_score's internal lookup table
    and clamps its tokenizer's model_max_length if it carries a sentinel value.
    """
    # Register in the lookup table so bert_score does not raise KeyError
    if model_name not in bert_score_utils.model2layers:
        bert_score_utils.model2layers[model_name] = num_layers

    # Patch the tokenizer class to clamp model_max_length at load time
    original_from_pretrained = AutoTokenizer.from_pretrained.__func__

    def patched_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        tokenizer = original_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs)
        if (pretrained_model_name_or_path == model_name
                and tokenizer.model_max_length > sys.maxsize):
            tokenizer.model_max_length = max_length
        return tokenizer

    AutoTokenizer.from_pretrained = classmethod(patched_from_pretrained)






def evaluate_generation_dataset(
    generation_results: list[dict],
    bertscore_model_roberta: str = "roberta-large",
    bertscore_model_biomedical: str = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract",
    bertscore_biomedical_num_layers: int = 12,
    device: str = "cpu"
) -> tuple[list[dict], dict]:
    """
    Evaluates generation results over the full dataset.

    Args:
        generation_results        : Output of generate_dataset().
        bertscore_model_roberta   : HuggingFace model name for roberta BertScore.
        bertscore_model_biomedical: HuggingFace model name for biomedical BertScore.
        bertscore_biomedical_num_layers: Number of layers for the biomedical model.
        device                    : Device for BertScore computation.

    Returns:
        per_query_results : List of per-query metric dicts.
        averaged          : Dict of macro-averaged metrics across queries.
    """
    generated_texts = [e['generated'] for e in generation_results]
    gold_texts = [
        e['answer'][0] if isinstance(e['answer'], list) else e['answer']
        for e in generation_results
    ]

    # Register biomedical model in bert_score's lookup table and patch
    # its tokenizer to avoid OverflowError from sentinel model_max_length
    register_bertscore_model(bertscore_model_biomedical, num_layers=bertscore_biomedical_num_layers)

    # BERTscore can be batched for more efficiency
    print(f"Computing BertScore with {bertscore_model_roberta}...")
    P_rob, R_rob, F1_rob = bert_score_fn(
        generated_texts, gold_texts,
        model_type=bertscore_model_roberta,
        device=device,
        verbose=False
    )

    print(f"Computing BertScore with {bertscore_model_biomedical}...")
    P_bio, R_bio, F1_bio = bert_score_fn(
        generated_texts, gold_texts,
        model_type=bertscore_model_biomedical,
        num_layers=bertscore_biomedical_num_layers,
        device=device,
        verbose=False
    )

    bertscore_results = {
        'roberta': {
            'P': P_rob.tolist(),
            'R': R_rob.tolist(),
            'F1': F1_rob.tolist()
        },
        'biomedical': {
            'P': P_bio.tolist(),
            'R': R_bio.tolist(),
            'F1': F1_bio.tolist()
        }
    }

    scorer = rouge_scorer.RougeScorer(
        ['rouge1', 'rouge2', 'rougeL'],
        use_stemmer=False
    )

    per_query_results = [
        evaluate_generation(entry, scorer, bertscore_results, i)
        for i, entry in enumerate(tqdm(generation_results, desc="Evaluating generation"))
    ]

    averaged = average_generation_metrics(per_query_results)

    return per_query_results, averaged


def average_generation_metrics(per_query_results: list[dict]) -> dict:
    """
    Macro-averages every numeric metric over the per-query results of evaluate_generation().
    Also used by evaluation/mergeShards.py to recompute the averages of a run split into shards.
    """
    numeric_keys = [
        k for k in per_query_results[0].keys()
        if k not in ('id', 'query', 'generated', 'answer', 'prompt')
    ]
    return {
        metric: float(np.mean([r[metric] for r in per_query_results]))
        for metric in numeric_keys
    }