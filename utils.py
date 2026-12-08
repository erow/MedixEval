import json
from datasets import load_dataset
from tqdm import tqdm
import requests
import re
from openai import OpenAI
import base64
import io
from filelock import FileLock
import subprocess
import time
import psutil
import os
import shlex
from PIL import Image
from medical_scoring import selected_system_prompt

# vLLM server settings, overridable from the environment (e.g. by a Slurm launcher)
MEDIX_VLLM_PORT = int(os.getenv("MEDIX_VLLM_PORT", "8005"))
VLLM_URL = f"http://localhost:{MEDIX_VLLM_PORT}/v1/"


def load_jsonl(file_path, dedupe=True):
    """Load a JSONL file, skipping corrupt lines. With dedupe, keep the last record per id."""
    data = []
    if not os.path.exists(file_path):
        return data
    with open(file_path, 'r', encoding='utf-8') as file:
        for i, line in enumerate(file):
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"Warning: skipping corrupt line {i + 1} in {file_path}")
    if dedupe:
        by_id = {}
        for d in data:
            by_id[d.get("id")] = d
        data = list(by_id.values())
    return data


def repair_jsonl(file_path):
    """Drop a trailing partial line (e.g. left by a killed run) so new appends start on a fresh line."""
    if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
        return
    with open(file_path, 'rb+') as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b'\n':
            return
        f.seek(0)
        content = f.read()
        cut = content.rfind(b'\n') + 1
        f.truncate(cut)
    print(f"Repaired {file_path}: removed a partial trailing line ({len(content) - cut} bytes)")


def load_completed_ids(file_path):
    """Return the set of sample IDs already present in a JSONL file."""
    ids = set()
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            for line in f:
                try:
                    ids.add(json.loads(line).get("id"))
                except json.JSONDecodeError:
                    continue
    return ids


def load_dataset_with_params(params, dataset_name):
    """Load a dataset from HuggingFace and format samples for evaluation."""
    option_keys = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    os.makedirs("./tmp", exist_ok=True)

    path = params["path"]
    name = params.get("name", "default")
    split = params.get("split", "test")

    if name == "default":
        ds = load_dataset(path, trust_remote_code=True, num_proc=8)[split]
    else:
        ds = load_dataset(path, name=name, trust_remote_code=True, num_proc=8)[split]
    ds_tmp = []
    c = 0

    for sample in tqdm(ds):
        # SLAKE: download images on first run, skip non-English samples
        if dataset_name == "slake_vqa":
            slake_dir = './tmp/slake'
            if not os.path.exists(os.path.join(slake_dir,"imgs.zip")) and not os.path.exists(os.path.join(slake_dir,"imgs")):
                os.system("wget https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/imgs.zip")
                os.system(f"unzip imgs.zip -d {slake_dir}")
            if sample.get("q_lang") != "en":
                continue

        # MIMIC: download images from PhysioNet on first run
        if "mimic" in dataset_name:
            mimic_dir = './tmp/mimic'
            if not os.path.exists(mimic_dir):
                os.makedirs(mimic_dir)
            if os.listdir(mimic_dir) == [] or len(os.listdir(mimic_dir)) < 100:
                image_path = sample.get("image")
                cmd = f"wget -nd -r -N -c -np -P {mimic_dir} --user {os.getenv('PHYSIONET_UNAME','')} --password {os.getenv('PHYSIONET_PWD','')} {image_path}"
                os.system(cmd)
                image_path = image_path.split("/")[-1]
                image_path = os.path.join(mimic_dir, image_path)
                sample["image"] = Image.open(image_path).convert("RGB")
            else:
                image_path = sample.get("image")
                image_path = image_path.split("/")[-1]
                image_path = os.path.join(mimic_dir, image_path)
                sample["image"] = Image.open(image_path).convert("RGB")

        # Build question and answer from dataset config columns
        if dataset_name.startswith('medbench_') and isinstance(params.get('question_column'), list):
            question = "\n".join(str(sample.get(key) or "").strip() for key in params['question_column']).strip()
            choices = [sample.get(key) for key in params['choices_column']]
            question += "\n\n" + "\n".join(f"{option_keys[i]}: {choice}" for i, choice in enumerate(choices))
            answer_index = int(sample[params['answer_id']])
            answer = choices[answer_index]
        elif isinstance(params.get('question_column'), list):
            question = ""
            for question_column in params.get('question_column'):
                question += f"{question_column.lower().capitalize()}:\n{sample.get(question_column)[0] if isinstance(sample.get(question_column),list) else sample.get(question_column)}\n\n"
            choices = params.get("choices")
            question += f"Choices:"
            for i, option in enumerate(choices):
                if option is not None:
                    question+=f"\n{option_keys[i]}. {option}"
            answer = ""
            for answer_column in params.get("answer"):
                answer += sample.get(answer_column)+"\n"
        else:
            question = f"{sample.get(params.get('question_column'))}" if sample.get(params.get('question_column')) is not None else ""
            choices = []
            if isinstance(params.get("choices_column"), list) and params.get("choices_column") != []:
                question+="\n\nChoices:"
                for choice in params.get("choices_column"):
                    choices.append(sample.get(choice))
            if isinstance(params.get("choices_column"), str):
                question+="\n\nChoices:"
                choices = sample.get(params.get("choices_column"))
                if isinstance(choices, dict):
                    choices = list(choices.values())
            for i, option in enumerate(choices):
                if option is not None:
                    question+=f"\n{option_keys[i]}. {option}"
            if 'answer_id' in params:
                answer = choices[sample.get(params.get("answer_id"))]
            if 'answer_column' in params:
                answer = sample.get(params.get("answer_column"))

        # Resolve image: SLAKE uses img_name, others use image or image_id column
        image_pil = Image.open(os.path.join(slake_dir,"imgs",sample['img_name'])).convert("RGB") if sample.get('img_name') else sample.get("image").convert("RGB") if sample.get("image") else sample.get("image_id").convert("RGB") if sample.get("image_id") else None

        # Override question for MIMIC-specific tasks
        if dataset_name == 'mimic_cxr_report_generation':
            question = """Generate a detailed report based on the scan."""
        if dataset_name == 'mimic_cxr_report_summarization':
            question = f"""Write a short summary of the following report.\n\nReport:\n{sample.get("report")}:"""
            image_pil = None

        sample_updated = {
            "id": f"{dataset_name}_{c}",
            "image": image_pil,
            "question": question.strip(),
            "answer": answer.strip(),
            "answer_idx": sample.get("answer_idx") if "answer_idx" in sample else None,
            "answer_label": option_keys[int(sample[params['answer_id']])] if dataset_name.startswith('medbench_')
                            and 'answer_id' in params else None,
            "choices": choices if dataset_name.startswith('medbench_') else None,
        }
        ds_tmp.append(sample_updated)
        c+=1
    if params.get('expected_count') is not None and len(ds_tmp) != params['expected_count']:
        raise ValueError(f"{dataset_name}: expected {params['expected_count']} records, got {len(ds_tmp)}")
    return ds_tmp


def convert_to_underscored(model_name):
    """Convert 'org/model-name' to 'model_name' for use in file paths."""
    split = model_name.split('/')
    model_name = split[-2] if split[-1].strip() == "" else split[-1]
    return re.sub(r'[^a-zA-Z0-9]', '_', model_name)


def generate(sample, model_name):
    """Generate a model response for a single sample via the vLLM server."""
    image = sample.get("image")
    question = sample.get("question")

    client = OpenAI(
        base_url=VLLM_URL,
        api_key="DUMMY_KEY",
    )

    prompt_mode = os.getenv('MEDIX_SYSTEM_PROMPT_MODE', 'no')
    system = selected_system_prompt(prompt_mode, os.getenv('SYSTEM_PROMPT'))
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]}] if system is not None else []

    # Optionally force chain-of-thought by appending <think> token
    text = question + " <think>" if int(os.getenv("FORCE_THINK", "0")) and prompt_mode != 'direct' else question

    if image is not None:
        image_buffer = io.BytesIO()
        image.save(image_buffer, format='JPEG')
        image_url = 'data:image/jpeg;base64,' + base64.b64encode(image_buffer.getvalue()).decode()
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                },
                {"type": "text", "text": text}
            ]
        })
    else:
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": text}]
        })

    # Optional JSON for the server's chat template, e.g. {"enable_thinking": false}
    template_kwargs = os.getenv("MEDIX_CHAT_TEMPLATE_KWARGS")
    extra_body = {"chat_template_kwargs": json.loads(template_kwargs)} if template_kwargs else None

    completion = client.chat.completions.create(
        model=model_name,
        messages=messages,
        max_tokens=int(os.getenv("MEDIX_MAX_TOKENS", "2048")),
        temperature=0.0,
        top_p=1.0,
        timeout=180,
        extra_body=extra_body,
    )

    message = completion.choices[0].message
    return {
        "response": message.content,
        "reasoning": _get_reasoning(message),
        "finish_reason": completion.choices[0].finish_reason,
        "usage": _usage_dict(completion),
    }


def _get_reasoning(message):
    """Reasoning text split out by the server (vLLM reasoning parser / OpenRouter), if any."""
    for key in ("reasoning_content", "reasoning"):
        value = getattr(message, key, None)
        if value is None and getattr(message, "model_extra", None):
            value = message.model_extra.get(key)
        if value:
            return value
    return None


def _usage_dict(completion):
    """Token usage of a completion as a plain dict (keeps provider extras such as OpenRouter cost)."""
    usage = getattr(completion, "usage", None)
    if usage is None:
        return None
    return usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else dict(usage)


def sum_usage(usages):
    """Sum numeric fields of several usage dicts (nested dicts are summed recursively)."""
    total = {}
    for usage in usages:
        for key, value in (usage or {}).items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)):
                total[key] = total.get(key, 0) + value
            elif isinstance(value, dict):
                total[key] = sum_usage([total.get(key, {}), value])
    return total


LOCAL_JUDGE_URL = VLLM_URL
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def resolve_judge_server(judge_server, judge_api_key=None):
    """Map --judge_server to (base_url, api_key).
    'local' -> vLLM started by eval.py, 'openrouter' -> OpenRouter, anything else is an
    OpenAI-compatible base URL (e.g. http://nid005000:8000/v1).
    """
    if judge_server == 'local':
        return LOCAL_JUDGE_URL, judge_api_key or "DUMMY_KEY"
    if judge_server == 'openrouter':
        api_key = judge_api_key or os.getenv('OPENROUTER_API_KEY')
        assert api_key, "OPENROUTER_API_KEY is not set. Export it before running:\n  export OPENROUTER_API_KEY=your_openrouter_key"
        return OPENROUTER_URL, api_key
    if not judge_server.startswith(("http://", "https://")):
        raise ValueError(f"--judge_server must be 'local', 'openrouter' or an http(s) URL, got {judge_server!r}")
    return judge_server, judge_api_key or os.getenv("JUDGE_API_KEY") or "EMPTY"


def _create_eval_client(judge_server='local', judge_api_key=None):
    """Create an OpenAI-compatible client for the eval judge model."""
    base_url, api_key = resolve_judge_server(judge_server, judge_api_key)
    return OpenAI(base_url=base_url, api_key=api_key)


def _eval_completion(client, model_name, messages, max_tokens=512):
    """Request a completion from the eval judge model."""
    return client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
        top_p=1.0,
        timeout=180
    )


def _run_eval_rounds(client, model_name, messages, num_rounds=3, max_tokens=512, rounds_log=None):
    """Run multiple evaluation rounds, asking the judge to reevaluate each time.
    Returns list of scores from each round. Raw judge outputs and usage are appended to rounds_log.
    """
    scores = []
    for i in range(num_rounds):
        completion = _eval_completion(client, model_name, messages, max_tokens)
        out = completion.choices[0].message.content or ""
        if rounds_log is not None:
            rounds_log.append({
                "response": out,
                "reasoning": _get_reasoning(completion.choices[0].message),
                "finish_reason": completion.choices[0].finish_reason,
                "usage": _usage_dict(completion),
            })
        messages.append({
            "role": "assistant",
            "content": [{"type": "text", "text": out}]
        })
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": "Please reevaluate and make sure your judgment is correct."}]
        })
        if '</think>' in out:
            out = out.split('</think>')[-1].strip()
        elif '</thinking>' in out:
            out = out.split('</thinking>')[-1].strip()
        start = out.find("{")
        end = out.rfind("}") + 1
        out = out[start:end]
        out = json.loads(out)
        scores.append(out['score'])
    return scores, out


def evaluate(sample, model_name="Qwen/Qwen3-14B", judge_server='local', judge_api_key=None,
             judge_max_tokens=512, rounds_log=None):
    """Score a predicted answer against the ground truth using an LLM judge.
    MIMIC tasks use averaged 0-5 scores; all others use majority-vote binary scoring.
    """
    question = sample["question"]
    correct_answer = sample["answer"]
    predicted_answer = sample["response"] or ""  # None when the model never left its reasoning block

    if '</think>' in predicted_answer:
        predicted_answer = predicted_answer.split('</think>')[-1].strip()
    elif '</thinking>' in predicted_answer:
        predicted_answer = predicted_answer.split('</thinking>')[-1].strip()

    client = _create_eval_client(judge_server, judge_api_key)

    no_think_suffix = " /no_think"

    BASE_PROMPT = f"""You are a medical expert.

Your task is to evaluate whether the Predicted Answer correctly answers the Medical Question, based on the Ground Truth (Correct Answer) provided.

Question:
{question}

Correct Answer:
{correct_answer}

Predicted Answer:
{predicted_answer}

Score 1 if the predicted answer matches the correct answer either fully in text or by indicating the correct option label (e.g., "B", "Option B", or a paraphrased version that clearly identifies the correct choice). Score 0 if the predicted answer is incorrect or points to the wrong option.

Respond strictly in the following JSON format:

```json
{{
"score": <score>
}}
```{no_think_suffix}"""

    MIMIC_PROMPT = f"""You are a medical expert evaluating the clinical accuracy, completeness, and relevance of a generated medical report or summary.

Your task is to compare an AI-generated report or summary to a reference (gold standard) report or summary, based on a clinical instruction or question. Assess the generated output on how well it preserves key clinical information, factual correctness, and clinical reasoning relevant to the task.

Assign a score between 0 and 5 using the following scale:

0 - Completely incorrect: Clinically irrelevant, misleading, or factually wrong. No meaningful alignment with the instruction or reference.

1 - Poor match: Barely relevant or mostly incorrect. Contains significant clinical misinformation or omits nearly all critical details.

2 - Weak match: Some fragments of relevant content are present, but major clinical errors or omissions exist. Clinical utility is low.

3 - Fair match: Contains several relevant points, but includes notable errors, missing findings, or misinterpretations that affect clinical reliability.

4 - Good match: Mostly accurate and clinically sound. Minor issues or missing details, but the overall meaning and purpose are preserved.

5 - Perfect or near-perfect match: Clinically accurate, complete, and faithful to the instruction and reference. No significant omissions or errors.

Respond only in the following example JSON format:

Example JSON format:
```json
{{
"score": <score between 0 and 5>
}}
```

Now, evaluate the following:

### Clinical Instruction or Question::
{question}

### Reference Report or Summary:
{correct_answer}

### AI-Generated Report or Summary:
{predicted_answer}{no_think_suffix}"""

    PROMPT = MIMIC_PROMPT if 'mimic' in sample["id"] else BASE_PROMPT
    messages = [
        {"role": "user", "content": [{"type": "text", "text": PROMPT}]}
    ]

    scores, out = _run_eval_rounds(client, model_name, messages, max_tokens=judge_max_tokens, rounds_log=rounds_log)
    out['round_scores'] = scores

    # MIMIC: average the 0-5 scores; others: majority vote on binary 0/1
    if 'mimic' in sample["id"]:
        out['score'] = sum(scores) / len(scores)
    else:
        out['score'] = 1 if scores.count(1) >= 2 else 0

    return out


def process_sample(sample, output_file, model_name):
    """Generate a response for a sample and append to the output JSONL file.
    Returns None (and writes nothing) on failure so the sample is retried on the next pass.
    """
    try:
        gen = generate(sample, model_name)
    except Exception as e:
        print(f"\n[generate] {sample['id']} failed: {type(e).__name__}: {e}")
        return None
    result = {
        "id": sample["id"],
        "question": sample["question"],
        "answer": sample["answer"],
        "response": gen["response"],
        "answer_idx": sample.get("answer_idx"),
        "answer_label": sample.get("answer_label"),
        "choices": sample.get("choices"),
        "reasoning": gen["reasoning"],
        "finish_reason": gen["finish_reason"],
        "usage": gen["usage"],
        "model": model_name,
    }

    lock_file = f"{output_file}.lock"
    with FileLock(lock_file):
        with open(output_file, 'a') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    return result


def process_evaluation(sample, eval_file, model_name, judge_server='local', judge_api_key=None, judge_max_tokens=512):
    """Evaluate a sample's response and append to the eval JSONL file.
    Returns None (and writes nothing) on failure so the sample is retried on the next pass.
    """
    rounds = []
    try:
        evaluation_result = evaluate(sample, model_name, judge_server, judge_api_key, judge_max_tokens, rounds)
    except Exception as e:
        print(f"\n[evaluate] {sample['id']} failed: {type(e).__name__}: {e}")
        return None

    result = dict(sample)
    result['answer_idx'] = sample.get("answer_idx")
    result['evaluation'] = evaluation_result
    result['judge'] = {
        "model": model_name,
        "server": judge_server,
        "rounds": rounds,
        "usage": sum_usage(r["usage"] for r in rounds),
    }

    lock_file = f"{eval_file}.lock"
    with FileLock(lock_file):
        with open(eval_file, 'a') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    return result


def start_vllm_server(model_name, tensor_parallel_size):
    """Start a vLLM server as a background process and block until it's ready.
    Env overrides: MEDIX_VLLM_PORT, MEDIX_VLLM_MAX_MODEL_LEN, MEDIX_VLLM_GPU_MEMORY_UTILIZATION, MEDIX_VLLM_SERVE_ARGS (extra flags).
    """
    cmd = [
        "vllm", "serve", model_name,
        "--tensor-parallel-size", str(tensor_parallel_size),
        "--max-model-len", os.getenv("MEDIX_VLLM_MAX_MODEL_LEN", "512000"),
        "--max-num-seqs", "256",
        "--port", str(MEDIX_VLLM_PORT),
        "--trust-remote-code",
        "--gpu-memory-utilization", os.getenv("MEDIX_VLLM_GPU_MEMORY_UTILIZATION", "0.95"),
        "--enable-chunked-prefill",
    ] + shlex.split(os.getenv("MEDIX_VLLM_SERVE_ARGS", ""))

    print(f"Starting VLLM server with model {model_name}: {' '.join(cmd)}")

    os.makedirs("./logs", exist_ok=True)
    log_file_path = os.getenv("MEDIX_VLLM_LOG_FILE", "./logs/vllm_logs.txt")
    print(f"Check {log_file_path} for vLLM logs...")
    log_file = open(log_file_path, "w")

    server_process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=log_file
    )

    url = f"{VLLM_URL}models"
    print("Waiting for VLLM server to become available...")

    while True:
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            print("\nServer is up and model is ready.")
            break
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            if server_process.poll() is not None:
                raise RuntimeError(f"vLLM server exited with code {server_process.returncode}; see {log_file_path}")
            print(".", end="", flush=True)
            time.sleep(5)
        except requests.exceptions.RequestException as e:
            print(f"\nUnexpected error: {e}")
            break

    return server_process


def kill_server_process(process):
    """Kill the vLLM server process and all its children."""
    if process:
        print("Shutting down VLLM server...")
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                child.terminate()
            parent.terminate()

            gone, still_alive = psutil.wait_procs([parent], timeout=10)
            for p in still_alive:
                p.kill()

            print("VLLM server process terminated successfully")
        except Exception as e:
            print(f"Error killing VLLM server: {e}")
            process.kill()
