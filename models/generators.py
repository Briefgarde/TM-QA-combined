"""
Generators compared in the thesis, with their loading settings and the prompts used with them.

    BioMedLM     stanford-crfm/BioMedLM      2.7B  biomedical, base (no instruction tuning)
    MedGemma-4B  google/medgemma-4b-it       4.3B  biomedical, instruction-tuned
    Qwen2.5-3B   Qwen/Qwen2.5-3B-Instruct    3.1B  general-purpose, instruction-tuned
    Qwen2.5-7B   Qwen/Qwen2.5-7B-Instruct    7.6B  general-purpose, instruction-tuned (size)

BioMedLM gets a plain completion prompt ("Context: ...\nQuestion: ...\nAnswer:").
The instruction-tuned models get their own chat format (tokenizer.apply_chat_template):
a system message with the instructions, then a user message with the context and the question.
The system message is built from three parts so that the decision scoring
(evaluation/score_decisions.py) can swap the answer instruction for a yes/no one and keep
everything else identical:

    ROLE + " " + TASK (with or without context) + " " + ANSWER_INSTRUCTION
"""

GENERATORS = {
    # name (HF id or path)          short name     chat template  weights dtype
    "stanford-crfm/BioMedLM":     {"short": "BioMedLM",    "chat": False, "dtype": "float16"},
    "google/medgemma-4b-it":      {"short": "MedGemma-4B", "chat": True,  "dtype": "bfloat16"},
    "Qwen/Qwen2.5-3B-Instruct":   {"short": "Qwen2.5-3B",  "chat": True,  "dtype": "bfloat16"},
    "Qwen/Qwen2.5-7B-Instruct":   {"short": "Qwen2.5-7B",  "chat": True,  "dtype": "bfloat16"},
}
SHORT_TO_NAME = {v["short"]: k for k, v in GENERATORS.items()}

# ------------------------------------------------------------------ chat prompts
ROLE = "You are a biomedical expert."
TASK_CONTEXT = "Answer the question using the context provided."
TASK_NO_CONTEXT = "Answer the question."
ANSWER_INSTRUCTION = "Reply with a short answer of one or two sentences, in plain text."
# used by score_decisions.py in place of ANSWER_INSTRUCTION
DECISION_INSTRUCTION = {
    2: "Reply with one word: yes or no.",
    3: "Reply with one word: yes, no, or maybe.",
}

SYSTEM_PROMPT = f"{ROLE} {TASK_CONTEXT} {ANSWER_INSTRUCTION}"
SYSTEM_PROMPT_NO_CONTEXT = f"{ROLE} {TASK_NO_CONTEXT} {ANSWER_INSTRUCTION}"
USER_TEMPLATE = "Context: {context}\n\nQuestion: {query}"
USER_TEMPLATE_NO_CONTEXT = "Question: {query}"


def generator_profile(name: str) -> dict:
    """Settings of a known generator. Unknown names get BioMedLM-style settings (no chat template,
    float16); override them with USE_CHAT_TEMPLATE / GEN_DTYPE in testingScript.py."""
    if name in GENERATORS:
        return {"name": name, **GENERATORS[name]}
    return {"name": name, "short": name.rstrip("/").split("/")[-1], "chat": False, "dtype": "float16"}


def chat_renderer(tokenizer, system_prompt: str, user_template: str):
    """
    Returns render(context, query) -> the full prompt string in the model's chat format,
    ending with the start of the assistant turn (add_generation_prompt=True).
    The string already contains the model's special tokens (e.g. Gemma's <bos>): tokenize it
    with add_special_tokens=False.
    """
    if tokenizer.chat_template is None:
        raise ValueError(f"tokenizer of {tokenizer.name_or_path} has no chat template")

    def render(context: str, query: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_template.format(context=context, query=query)},
        ]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    return render
