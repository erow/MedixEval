import argparse
import sys
import hashlib
from pathlib import Path
import re
from functools import partial
from tqdm import tqdm
import yaml
import os
import concurrent.futures
import pandas as pd
from utils import *
from medical_scoring import embedding_score, extract_answer, rule_score, selected_system_prompt


def str2bool(value):
    """Parse true/false flags; `--generate` alone also means true."""
    if isinstance(value, bool):
        return value
    if value.lower() in ('true', '1', 'yes', 'y'):
        return True
    if value.lower() in ('false', '0', 'no', 'n'):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean, got {value!r}")


def task_of(sample_id):
    """'medqa_12' -> 'medqa'."""
    return "_".join(sample_id.split('_')[:-1])


def run_pass(worker_func, samples, num_workers):
    """Run worker_func over samples; returns how many succeeded (workers return None on failure)."""
    done = 0
    if num_workers <= 1:
        for sample in tqdm(samples):
            done += worker_func(sample) is not None
        return done
    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as executor:
        futures = [executor.submit(worker_func, sample) for sample in samples]
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures)):
            try:
                done += future.result() is not None
            except Exception as e:  # e.g. a crashed worker process
                print(f"\nWorker error: {type(e).__name__}: {e}")
    return done


def run_until_complete(name, samples, out_file, worker_func, num_workers, max_retries, before_pass=None):
    """Process samples whose id is not yet in out_file, retrying failures up to max_retries passes.
    Returns True when every sample is done.
    """
    repair_jsonl(out_file)
    total = len(samples)
    for attempt in range(1, max_retries + 1):
        completed_ids = load_completed_ids(out_file)
        remaining = [s for s in samples if s["id"] not in completed_ids]
        if not remaining:
            print(f"All {total} samples {name}.")
            return True
        if attempt == 1 and total - len(remaining):
            print(f"Resuming: {total - len(remaining)}/{total} already {name}.")
        if before_pass:
            before_pass()
        print(f"[pass {attempt}/{max_retries}] {len(remaining)}/{total} samples to be {name} "
              f"using {num_workers} workers...")
        run_pass(worker_func, remaining, num_workers)

    missing = total - len(load_completed_ids(out_file) & {s["id"] for s in samples})
    if missing:
        print(f"Warning: {missing}/{total} samples still not {name} after {max_retries} passes. "
              f"Re-run the same command to resume.")
        return False
    print(f"All {total} samples {name}.")
    return True


def save_judgment(sample, path, evaluation, method, model=None):
    result = dict(sample)
    result['evaluation'] = evaluation
    result['judge'] = {'method': method, 'model': model}
    with FileLock(path + '.lock'):
        with open(path, 'a') as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
    return result


def rule_judgment(sample, path):
    return save_judgment(sample, path, rule_score(sample), 'rule', 'medical-benchmarks-direct-answer-v3')


def embedding_judgments(samples, path, model_name, threshold, batch_size):
    """Load one medical encoder and score pending answers in batches."""
    from sentence_transformers import SentenceTransformer
    import numpy as np

    repair_jsonl(path)
    pending = [sample for sample in samples if sample['id'] not in load_completed_ids(path)]
    if not pending:
        return
    model = SentenceTransformer(model_name, local_files_only=True)
    for start in tqdm(range(0, len(pending), batch_size), desc='Medical embeddings'):
        batch = pending[start:start + batch_size]
        pairs = []
        for sample in batch:
            prediction = extract_answer(sample.get('response'))
            if sample.get('answer_label') and sample.get('choices'):
                label = re.fullmatch(r'(?:option\s+)?\(?([A-D])\)?[.\s]*', prediction, re.I)
                if label:
                    prediction = sample['choices']['ABCD'.index(label.group(1).upper())]
            pairs.append((prediction, sample['answer']))
        flat = [text for pair in pairs for text in pair]
        vectors = model.encode(flat, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
        for i, sample in enumerate(batch):
            similarity = float(np.dot(vectors[2*i], vectors[2*i+1])) if pairs[i][0] else 0.0
            save_judgment(sample, path, embedding_score(sample, similarity, threshold), 'embedding', model_name)


def main():
    parser = argparse.ArgumentParser(description='Evaluate models on medical datasets')
    parser.add_argument('--tasks', nargs='+', required=True, help='List of tasks/datasets to evaluate on')
    parser.add_argument('--config', type=str, default='tasks.yaml', help='Path to the dataset configuration YAML file')
    parser.add_argument('--output_dir', type=str, default='results', help='Directory to save evaluation results')
    parser.add_argument('--num_workers', type=int, default=1, help='Number of workers for parallel processing')
    parser.add_argument('--generate', type=str2bool, nargs='?', const=True, default=False,
                        help='Generate responses for the given tasks')
    parser.add_argument('--evaluate', type=str2bool, nargs='?', const=True, default=False,
                        help='Evaluate the generated responses')
    parser.add_argument('--score', type=str2bool, nargs='?', const=True, default=False,
                        help='Calculate scores for the evaluation results')
    parser.add_argument('--model', type=str, default='MBZUAI/MediX-R1-8B', help='Model name for generation')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Results subdirectory name (default: derived from --model; set it for checkpoint paths)')
    parser.add_argument('--eval_model', type=str, default='Qwen/Qwen3-14B', help='Model name for evaluation')
    parser.add_argument('--tensor_parallel_size', type=str, default="1", help='Tensor parallel size for vllm server')
    parser.add_argument('--judge_server', type=str, default='local',
                        help="Judge server: 'local' (start vLLM), 'openrouter', or the base URL of any "
                             "OpenAI-compatible server, e.g. http://nid005123:8000/v1")
    parser.add_argument('--judge_api_key', type=str, default=None,
                        help='API key for the judge server (default: OPENROUTER_API_KEY for openrouter, '
                             'JUDGE_API_KEY or "EMPTY" for a custom URL)')
    parser.add_argument('--judge_max_tokens', type=int, default=512,
                        help='Max tokens per judge call (raise this for judges that think before answering)')
    parser.add_argument('--max_retries', type=int, default=3,
                        help='Passes over failed samples before giving up (re-running the command resumes)')
    parser.add_argument('--system_prompt_mode', choices=('no', 'pv', 'direct'), default='no',
                        help='Generation system prompt: no (default), PV visual reasoning, or direct answer')
    parser.add_argument('--direct_prompt', action='store_true',
                        help='Compatibility alias for --system_prompt_mode direct')
    parser.add_argument('--judges', nargs='+', choices=('llm', 'embedding', 'rule'), default=['llm'],
                        help='Independent judgments to evaluate and report (default: llm)')
    parser.add_argument('--embedding_model', default='abhinand/MedEmbed-large-v0.1')
    parser.add_argument('--embedding_threshold', type=float, default=0.8)
    parser.add_argument('--embedding_batch_size', type=int, default=64)
    args = parser.parse_args()
    if args.direct_prompt:
        if args.system_prompt_mode not in ('no', 'direct'):
            parser.error('--direct_prompt conflicts with --system_prompt_mode pv')
        args.system_prompt_mode = 'direct'
    if not 0 <= args.embedding_threshold <= 1 or args.embedding_batch_size < 1:
        parser.error('embedding threshold must be in [0, 1] and batch size must be positive')
    args.judges = list(dict.fromkeys(args.judges))
    legacy_prompt = os.getenv('SYSTEM_PROMPT')
    if args.system_prompt_mode != 'no' and legacy_prompt:
        parser.error('SYSTEM_PROMPT conflicts with a named system prompt; unset it or use the default mode')
    effective_prompt = selected_system_prompt(args.system_prompt_mode, legacy_prompt)
    os.environ['MEDIX_SYSTEM_PROMPT_MODE'] = args.system_prompt_mode

    judge_url = None
    if args.evaluate and 'llm' in args.judges:
        try:
            judge_url, _ = resolve_judge_server(args.judge_server, args.judge_api_key)
        except (AssertionError, ValueError) as e:
            print(f"Error: {e}")
            sys.exit(1)

    # Load dataset configurations from YAML file
    try:
        if os.path.exists(args.config):
            with open(args.config, 'r') as file:
                dataset_configs = yaml.safe_load(file)
                print(f"Loaded dataset configurations from {args.config}")
        else:
            print(f"Configuration file {args.config} not found.")
            return
    except Exception as e:
        print(f"Error loading configuration from {args.config}: {e}")
        return

    # Build flat task list and config lookup from the nested YAML structure
    datasets_to_load = []
    configs_to_load = {}
    all_tasks = []
    default_all_tasks = []
    for cat in dataset_configs.keys():
        all_tasks += list(dataset_configs[cat].keys())
        if cat != 'medical':
            default_all_tasks += list(dataset_configs[cat].keys())
        for task in dataset_configs[cat]:
            configs_to_load[task] = dataset_configs[cat][task]

    for task in args.tasks:
        if task in all_tasks:
            datasets_to_load.append(task)
        elif task == "all":
            datasets_to_load += default_all_tasks
            break
        elif task in dataset_configs:
            datasets_to_load += list(dataset_configs[task].keys())
        else:
            print(f"Warning: Unknown dataset '{task}'")
    datasets_to_load = list(dict.fromkeys(datasets_to_load))  # drop duplicates, keep order

    if not datasets_to_load:
        print("No valid datasets selected. Available options:")
        print(f"- Individual datasets: {', '.join(all_tasks)}")
        print(f"- Groups: all, {', '.join(dataset_configs.keys())}")
        return

    # Set up output paths
    model_name = args.model
    model_name_underscored = args.run_name or convert_to_underscored(model_name)
    os.makedirs(os.path.join(args.output_dir, model_name_underscored), exist_ok=True)
    output_file = os.path.join(args.output_dir, model_name_underscored, f"{model_name_underscored}.jsonl")
    eval_file = os.path.join(args.output_dir, model_name_underscored, f"{model_name_underscored}_eval.jsonl")
    judge_files = {'llm': eval_file, **{
        method: os.path.join(args.output_dir, model_name_underscored,
                             f"{model_name_underscored}_eval_{method}.jsonl") for method in ('embedding', 'rule')}}
    settings_file = os.path.join(args.output_dir, model_name_underscored, 'judgment_settings.json')
    settings = {'model': model_name, 'tasks': datasets_to_load,
                'system_prompt_mode': args.system_prompt_mode,
                'system_prompt': effective_prompt,
                'config_sha256': hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                'max_tokens': int(os.getenv('MEDIX_MAX_TOKENS', '2048')),
                'embedding_model': args.embedding_model, 'embedding_threshold': args.embedding_threshold}
    if os.path.exists(settings_file):
        with open(settings_file) as stream:
            previous = json.load(stream)
        if 'system_prompt_mode' not in previous and 'direct_prompt' in previous:
            previous['system_prompt_mode'] = 'direct' if previous['direct_prompt'] else 'no'
            if previous['direct_prompt']:
                previous['system_prompt'] = selected_system_prompt('direct')
        if any(previous.get(key) != value for key, value in settings.items()):
            parser.error(f'run settings differ from {settings_file}; use a new --run_name')
    elif args.generate or args.evaluate:
        if args.system_prompt_mode != 'no' and os.path.exists(output_file):
            parser.error('named-prompt generation cannot resume a run without judgment_settings.json')
        with open(settings_file, 'w') as stream:
            json.dump(settings, stream, indent=2)

    print(f"Model: {model_name}")
    print(f"Selected datasets: {datasets_to_load}")
    print(f"Results will be saved to: {output_file}")

    selected = set(datasets_to_load)
    ok = True

    # --- Phase 1: Generate responses ---
    if args.generate:
        servers = []
        try:
            all_samples = []
            for dataset_name in datasets_to_load:
                print(f"Loading dataset: {dataset_name}")
                all_samples += load_dataset_with_params(configs_to_load[dataset_name], dataset_name)

            def ensure_server():
                if not servers:
                    servers.append(start_vllm_server(model_name, args.tensor_parallel_size))

            worker_func = partial(process_sample, output_file=output_file, model_name=model_name)
            ok &= run_until_complete("generated", all_samples, output_file, worker_func,
                                     args.num_workers, args.max_retries, before_pass=ensure_server)
        finally:
            for server in servers:
                kill_server_process(server)

    # --- Phase 2: Evaluate responses with LLM judge ---
    if args.evaluate and 'llm' in args.judges:
        servers = []
        try:
            eval_model = args.eval_model
            print(f"Evaluating results using model: {eval_model} (judge server: {judge_url})")
            repair_jsonl(output_file)
            repair_jsonl(eval_file)
            all_responses = [r for r in load_jsonl(output_file) if task_of(r["id"]) in selected]

            # Resuming keys on sample id only, so flag records judged by a different model
            other_judges = {r.get("judge", {}).get("model") for r in load_jsonl(eval_file)} - {eval_model, None}
            if other_judges:
                print(f"Warning: {eval_file} already has records judged by {sorted(other_judges)}; "
                      f"those samples will not be re-judged with {eval_model}.")

            def ensure_server():
                if not servers and args.judge_server == 'local':
                    servers.append(start_vllm_server(eval_model, args.tensor_parallel_size))

            worker_func = partial(process_evaluation, eval_file=eval_file, model_name=eval_model,
                                  judge_server=args.judge_server, judge_api_key=args.judge_api_key,
                                  judge_max_tokens=args.judge_max_tokens)
            ok &= run_until_complete("evaluated", all_responses, eval_file, worker_func,
                                     args.num_workers, args.max_retries, before_pass=ensure_server)
            print("\nEvaluation completed.")
        finally:
            for server in servers:
                kill_server_process(server)

    if args.evaluate and ('rule' in args.judges or 'embedding' in args.judges):
        repair_jsonl(output_file)
        all_responses = [r for r in load_jsonl(output_file) if task_of(r['id']) in selected]
        if 'rule' in args.judges:
            path = judge_files['rule']
            ok &= run_until_complete('rule-scored', all_responses, path,
                                     partial(rule_judgment, path=path), args.num_workers, args.max_retries)
        if 'embedding' in args.judges:
            try:
                embedding_judgments(all_responses, judge_files['embedding'], args.embedding_model,
                                    args.embedding_threshold, args.embedding_batch_size)
            except Exception as error:
                print(f'Embedding judgment failed: {type(error).__name__}: {error}')
                ok = False

    # --- Phase 3: Aggregate scores ---
    if args.score:
        print("\nAggregating results...")
        for method in args.judges:
            if method == 'llm':
                repair_jsonl(eval_file)
            elif os.path.exists(judge_files[method]):
                repair_jsonl(judge_files[method])
        eval_results = {method: [r for r in load_jsonl(judge_files[method]) if task_of(r['id']) in selected]
                        for method in args.judges}
        scores = {}
        counts = {}

        # Initialize score accumulators per task
        for method in args.judges:
            for task in datasets_to_load:
                scores[(method, task)] = []
                counts[(method, task)] = 0

        # Accumulate scores from eval results
        for method, results in eval_results.items():
            for result in results:
                task = task_of(result['id'])
                scores[(method, task)].append(float(result['evaluation']['score']))
                counts[(method, task)] += 1
        for task in datasets_to_load:
            expected = configs_to_load[task].get('expected_count')
            if expected is not None:
                for method in args.judges:
                    if counts[(method, task)] != expected:
                        print(f'Incomplete {method} judgments for {task}: {counts[(method, task)]}/{expected}')
                        ok = False
        if not ok and any(configs_to_load[task].get('expected_count') for task in datasets_to_load):
            sys.exit(1)

        # Compute final accuracy per task (tasks with no evaluated samples are skipped)
        for method in args.judges:
            for task in datasets_to_load:
                key = (method, task)
                if not scores[key]:
                    print(f"Warning: no {method} judgments for '{task}', skipping it.")
                    del scores[key]
                else:
                    divisor = 5 if method == 'llm' and 'mimic' in task else 1
                    scores[key] = sum(scores[key]) / len(scores[key]) / divisor

        if not scores:
            print("No evaluation results to score.")
            if any(configs_to_load[task].get('expected_count') for task in datasets_to_load):
                sys.exit(1)
            return

        # Build results table
        score_file = os.path.join(args.output_dir, model_name_underscored, f"{model_name_underscored}_score.txt")
        data = {'Judge': [key[0] for key in scores], 'Task': [key[1] for key in scores],
                'N': [counts[key] for key in scores], 'Accuracy': list(scores.values())}
        df = pd.DataFrame(data)
        df['Accuracy (%)'] = df['Accuracy'].apply(lambda x: f"{x*100:.2f}%")

        for method in args.judges:
            values = [value for key, value in scores.items() if key[0] == method]
            if len(values) > 1:
                avg_score = sum(values) / len(values)
                summary_row = pd.DataFrame({'Judge': [method], 'Task': ['Overall'],
                                            'N': [sum(counts[key] for key in scores if key[0] == method)],
                                            'Accuracy': [avg_score],
                                            'Accuracy (%)': [f"{avg_score*100:.2f}%"]})
                df = pd.concat([df, summary_row], ignore_index=True)

        # Token usage totals (records written before usage logging have none)
        gen_usage = sum_usage(r.get("usage") for r in load_jsonl(output_file) if task_of(r["id"]) in selected)
        judge_usage = sum_usage(r.get("judge", {}).get("usage") for r in eval_results.get('llm', []))

        print("\nEvaluation Results:")
        print(df[['Judge', 'Task', 'N', 'Accuracy', 'Accuracy (%)']])
        print(f"\nGeneration usage: {gen_usage}")
        print(f"Judge usage: {judge_usage}")

        with open(score_file, 'a') as f:
            f.write(f"Model: {model_name}\n\n")
            f.write(df.to_string())
            f.write(f"\n\nGeneration usage: {gen_usage}\nJudge usage: {judge_usage}\n\n")

        print(f"\nResults saved to \033[1m{score_file}\033[0m\n")

    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
