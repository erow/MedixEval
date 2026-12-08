"""Direct-answer prompt and independent medical benchmark judgments."""

from collections import Counter
import re
import unicodedata

# The complete MBZUAI/medix-rl-data snapshot 1ab805f (51,335 train + 2,451
# test) has a maximum answer length of 87 whitespace-delimited words after
# removing the modality tag from `solution` (train id medix-rl-data_50778).
# The direct-answer allowance is 87 + 10.
DIRECT_MAX_WORDS = 97
DIRECT_SYSTEM = (
    "Answer the medical question using the supplied information and image, if present. "
    "Return only the answer, with no explanation, reasoning, caveats, or commentary. "
    "For a multiple-choice question, give only the single option letter A, B, C, or D. "
    f"For a yes/no question, give only yes or no. For other questions, give a short phrase of at most {DIRECT_MAX_WORDS} words. "
    "Put the answer in <answer>...</answer>."
)

# Same PV instruction as MedVLM's visual_reasoning_prompt() in
# medvlm/experiments/curated_targets.py.
PV_SYSTEM = (
    "You are a medical visual question answering assistant.\n"
    "Emit exactly one <vision>...</vision> block before <think>. Put all evidence tags inside it. Emit </vision> once after the last evidence as the end of visual evidence.\n"
    "Emit zero or more <evidence> tags, no more than 6. Each <evidence> tag wraps a short <concept>...</concept> and a <bbox>x1,y1,x2,y2</bbox> with integer coordinates normalized to [0, 1000] and x1 < x2, y1 < y2. Repeat the whole <evidence> tag for each pair. \n"
    "Do not put multiple <bbox> tags in one <evidence> block, and do not add attributes or extra text inside tag names.\n"
    "After </vision>, emit <think>...</think> and <answer>...</answer>, in that order. Output no text outside these tags."
)


def selected_system_prompt(mode, legacy_prompt=None):
    """Resolve a named prompt; retain old custom-prompt runs when mode is no."""
    return {'no': legacy_prompt, 'pv': PV_SYSTEM, 'direct': DIRECT_SYSTEM}[mode]


def extract_answer(response):
    text = response or ""
    for tag in ("think", "vision"):
        text = re.sub(fr"<{tag}>.*?</{tag}>", "", text, flags=re.S | re.I)
        if re.search(fr"<{tag}>", text, re.I):
            return ""
    answers = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, re.S | re.I)
    if answers:
        return answers[-1].strip()
    if re.search(r"</?answer>", text, re.I):
        return ""
    return text.strip()


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = re.sub(r"(?<!\d)[.,]|[.,](?!\d)", " ", text)
    text = re.sub(r"[^\w\s.,]", " ", text)
    numbers = dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
                       map(str, range(11))))
    return " ".join(numbers.get(word, word) for word in text.split() if word not in {"a", "an", "the"})


def rule_score(sample):
    """Return the former direct-answer rule result, with no semantic matching."""
    answer = extract_answer(sample.get("response"))
    label = sample.get("answer_label")
    if label:
        match = re.fullmatch(r"\s*(?:the\s+(?:correct\s+)?answer\s+is\s*:?\s*)?"
                             r"(?:option\s+)?[\(\[]?([A-D])[\)\]]?[.\s]*", answer, re.I)
        predicted = match.group(1).upper() if match else ""
        correct = predicted == label
        f1 = float(correct)
    else:
        predicted = normalize(answer)
        reference = normalize(sample["answer"])
        correct = bool(predicted) and predicted == reference
        common = sum((Counter(predicted.split()) & Counter(reference.split())).values())
        f1 = 2 * common / (len(predicted.split()) + len(reference.split())) if common else 0.0
    return {"score": int(correct), "token_f1": f1, "extracted_answer": answer, "normalized_prediction": predicted}


def embedding_score(sample, similarity, threshold):
    return {"score": int(similarity >= threshold), "similarity": float(similarity), "threshold": threshold}
