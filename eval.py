import argparse
import sys
from functools import partial
from tqdm import tqdm
import yaml
import os
import concurrent.futures
import pandas as pd
from utils import *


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
    args = parser.parse_args()

    # Validate judge server / API key upfront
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
    for cat in dataset_configs.keys():
        all_tasks += list(dataset_configs[cat].keys())
        for task in dataset_configs[cat]:
            configs_to_load[task] = dataset_configs[cat][task]

    for task in args.tasks:
        if task in all_tasks:
            datasets_to_load.append(task)
        elif task == "all":
            datasets_to_load += all_tasks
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
    if args.evaluate:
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

    # --- Phase 3: Aggregate scores ---
    if args.score:
        print("\nAggregating results...")
        repair_jsonl(eval_file)
        eval_results = [r for r in load_jsonl(eval_file) if task_of(r["id"]) in selected]
        scores = {}
        counts = {}

        # Initialize score accumulators per task
        for task in datasets_to_load:
            if 'mimic' in task:
                scores[task] = {'score_obtained': 0, 'score_total': 0}
            else:
                scores[task] = {'correct': 0, 'incorrect': 0}
            counts[task] = 0

        # Accumulate scores from eval results
        for result in eval_results:
            task = task_of(result["id"])
            score = result["evaluation"]['score']
            counts[task] += 1
            if 'mimic' in task:
                scores[task]['score_obtained'] += float(score)
                scores[task]['score_total'] += 5  # max score per sample
            else:
                if int(score):
                    scores[task]['correct'] += 1
                else:
                    scores[task]['incorrect'] += 1

        # Compute final accuracy per task (tasks with no evaluated samples are skipped)
        for task in datasets_to_load:
            if counts[task] == 0:
                print(f"Warning: no evaluated samples for '{task}', skipping it.")
                del scores[task]
            elif 'mimic' in task:
                scores[task] = scores[task]['score_obtained'] / scores[task]['score_total']
            else:
                scores[task] = scores[task]['correct'] / (scores[task]['correct'] + scores[task]['incorrect'])

        if not scores:
            print("No evaluation results to score.")
            return

        # Build results table
        score_file = os.path.join(args.output_dir, model_name_underscored, f"{model_name_underscored}_score.txt")
        data = {'Task': list(scores.keys()), 'N': [counts[t] for t in scores], 'Accuracy': list(scores.values())}
        df = pd.DataFrame(data)
        df['Accuracy (%)'] = df['Accuracy'].apply(lambda x: f"{x*100:.2f}%")

        if len(scores) > 1:
            avg_score = sum(scores.values()) / len(scores)
            summary_row = pd.DataFrame({'Task': ['Overall'],
                                        'N': [sum(counts[t] for t in scores)],
                                        'Accuracy': [avg_score],
                                        'Accuracy (%)': [f"{avg_score*100:.2f}%"]})
            df = pd.concat([df, summary_row], ignore_index=True)

        # Token usage totals (records written before usage logging have none)
        gen_usage = sum_usage(r.get("usage") for r in load_jsonl(output_file) if task_of(r["id"]) in selected)
        judge_usage = sum_usage(r.get("judge", {}).get("usage") for r in eval_results)

        print("\nEvaluation Results:")
        print(df[['Task', 'N', 'Accuracy', 'Accuracy (%)']])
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
