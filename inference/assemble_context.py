import random

from tqdm import tqdm

# Context assembling modes:
#   reranked : top_k sentences in reranker order (needs the reranker output)
#   full     : every candidate sentence, in original abstract order
#   gold     : top_k sentences by gold relevance_score (BioASQ only) -> upper bound for a reranker
#   random   : top_k randomly chosen sentences (seeded)               -> lower bound for a reranker
#   none     : no context at all (closed-book)                          -> does context help at all?
TOP_K_MODES = ("reranked", "gold", "random")   # modes that use top_k
NO_TOP_K_MODES = ("full", "none")
VALID_MODES = TOP_K_MODES + NO_TOP_K_MODES


def order_candidates(pool_entry: dict, scored: list[dict] | None, mode: str, random_seed: int = 42) -> list[dict]:
    """
    Returns the candidate sentences in the order they should be added to the context.
    - random: the shuffle depends only on (random_seed, query id), so a query gets the same
      sentences whatever the batch / shard it is in, and top-1 is included in top-2, etc.
      (nested like the reranked mode).
    - gold: sorted by relevance_score, descending; ties keep the original abstract order.
    """
    candidates = pool_entry['candidates']
    if mode == "reranked":
        return scored
    if mode == "full":
        return candidates
    if mode == "gold":
        return sorted(candidates, key=lambda c: c['relevance_score'], reverse=True)  # stable sort
    if mode == "random":
        shuffled = list(candidates)
        random.Random(f"{random_seed}|{pool_entry['id']}").shuffle(shuffled)
        return shuffled
    if mode == "none":
        return []
    raise ValueError(f"Unknown mode '{mode}'. Expected one of {VALID_MODES}.")

def assemble_context(
    pool_entry: dict,
    scored: list[dict],
    abstracts: dict | None,
    tokenizer,
    mode: str = "reranked",
    top_k: int = 10,
    max_context_tokens: int = 768,
    prompt_template: str = "Context: {context}\nQuestion: {query}\nAnswer:",
    random_seed: int = 42,
    prompt_renderer=None
) -> dict:
    """
    Assembles the prompt context for a single query.

    Args:
        pool_entry          : Single entry from the candidate pool, carrying id, query,
                              answer and pubmed_ids.
        scored              : Reranked candidate list from rerank(). Required for
                              mode='reranked', ignored for mode='full'.
        abstracts           : Unused, kept for backward compatibility (may be None).
                              mode='full' now reads pool_entry['candidates'] directly.
        tokenizer           : GenLM tokenizer, used for token counting.
        mode                : 'reranked' uses top_k sentences from scored in reranked order.
                              'full' uses all pool candidates in original (abstract) order.
                              'gold' uses the top_k candidates by gold relevance_score.
                              'random' uses top_k randomly chosen candidates (seeded).
                              'none' uses no context (prompt_template should then have no
                              {context} placeholder, or it is filled with an empty string).
        top_k               : Number of top sentences to use in reranked / gold / random mode.
        max_context_tokens  : Maximum number of tokens allowed for the prompt context,
                              leaving headroom in the model's context window for generation.
        prompt_template : Format string with {context} and {query} placeholders.
        random_seed         : Seed for mode='random'.
        prompt_renderer     : Optional render(context, query) -> prompt string, used instead of
                              prompt_template.format (chat models: the full chat-formatted prompt,
                              see models/generators.chat_renderer). The token budget is checked
                              on the rendered prompt, special tokens included.

    Returns:
        Dict with keys:
            'id'            : Query ID.
            'query'         : Query string.
            'answer'        : Gold answer string(s).
            'prompt'        : Fully assembled prompt string.
            'context_tokens': Token count of the assembled prompt.
            'n_sentences'   : Number of sentences included in the context.
            'mode'          : Mode used for assembly.
    """
    query_id = pool_entry['id']
    query = pool_entry['query']
    answer = pool_entry['answer']

    # For mode='full', the pool's candidates are already every abstract sentence, in pubmed_ids
    # order and original sentence order, so no external abstracts dict is needed.
    ordered = order_candidates(pool_entry, scored, mode, random_seed)
    if mode in TOP_K_MODES:
        ordered = ordered[:top_k]
    sentence_pool = [c['sentence'] for c in ordered]

    if prompt_renderer is None:
        def prompt_renderer(context, query):
            return prompt_template.format(context=context, query=query)

    # Greedily add sentences until the prompt would exceed max_tokens
    included_sentences = []
    for sentence in sentence_pool:
        candidate_context = " ".join(included_sentences + [sentence])
        candidate_prompt = prompt_renderer(candidate_context, query)
        context_token_count = len(tokenizer.encode(candidate_prompt, add_special_tokens=False))
        if context_token_count > max_context_tokens:
            break
        included_sentences.append(sentence)

    final_context = " ".join(included_sentences)
    final_prompt = prompt_renderer(final_context, query)
    final_token_count = len(tokenizer.encode(final_prompt, add_special_tokens=False))

    return {
        'id': query_id,
        'query': query,
        'answer': answer,
        'prompt': final_prompt,
        'context_token_count': final_token_count,
        'n_sentences': len(included_sentences),
        'mode': mode
    }


def assemble_context_dataset(
    pool: list[dict],
    scored_list: list[list[dict]],
    abstracts: dict | None,
    tokenizer,
    mode: str = "reranked",
    top_k: int = 10,
    max_context_tokens: int = 768,
    prompt_template: str = "Context: {context}\nQuestion: {query}\nAnswer:",
    random_seed: int = 42,
    prompt_renderer=None
) -> list[dict]:
    """
    Assembles prompt contexts for the full dataset.

    Args:
        pool               : Full candidate pool (train_pool, test_pool, or val_pool).
        scored_list        : List of rerank() outputs aligned with pool by index.
                             Only needed for mode='reranked' (pass None otherwise).
        abstracts          : Unused, kept for backward compatibility (may be None).
        tokenizer          : GenLM tokenizer.
        mode               : 'reranked', 'full', 'gold', 'random' or 'none' (see assemble_context).
        top_k              : Number of top sentences for reranked / gold / random mode.
        max_context_tokens : Token budget for the prompt context.
        prompt_template    : Format string with {context} and {query} placeholders.
        random_seed        : Seed for mode='random'.
        prompt_renderer    : Optional render(context, query) -> prompt (see assemble_context).

    Returns:
        List of context dicts, one per query, in the same order as pool.
    """
    if mode == "reranked" and scored_list is None:
        raise ValueError("scored_list must be provided for mode='reranked'.")

    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Expected one of {VALID_MODES}.")
    if mode != "reranked":
        scored_list = [None] * len(pool)

    contexts = []
    for pool_entry, scored in tqdm(
        zip(pool, scored_list),
        total=len(pool),
        desc=f"Assembling context ({mode})"
    ):
        contexts.append(assemble_context(
            pool_entry=pool_entry,
            scored=scored,
            abstracts=abstracts,
            tokenizer=tokenizer,
            mode=mode,
            top_k=top_k,
            max_context_tokens=max_context_tokens,
            prompt_template=prompt_template,
            random_seed=random_seed,
            prompt_renderer=prompt_renderer
        ))

    return contexts