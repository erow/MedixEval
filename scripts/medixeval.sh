#!/bin/bash
# Run MedixEval (generate -> LLM judge -> score) for one model inside the container.
# Usage: bash scripts/evaluation/medixeval.sh <model repo id or local path> [run_name]
# Normally launched by medixeval.sbatch; also works inside an salloc allocation.
#
# Env knobs (defaults in brackets):
#   TASKS         MedixEval task names / groups ["llm rad_vqa slake_vqa path_vqa pmc_vqa pmc_vqa_hard"]
#                 (mimic_cxr_report_generation needs PHYSIONET_UNAME / PHYSIONET_PWD)
#   PHASES        any of generate evaluate score ["generate evaluate score"]
#   JUDGE_SERVER  local | openrouter | OpenAI-compatible base URL [local]
#   JUDGE_MODEL   judge model name [Qwen/Qwen3-14B]; JUDGE_API_KEY for openrouter / custom servers
#   TP            tensor parallel size per vLLM replica [1]; DP replicas [GPUs / TP]
#   MAX_MODEL_LEN vLLM context length [32768]
#   NUM_WORKERS   concurrent requests [64]
#   MEDIXEVAL_DIR MedixEval checkout [/pfs/lustrep1/projappl/project_465003400/MedixEval]
#   MEDIXEVAL_WORK working dir for results/, tmp/ (SLAKE images) [$MEDVLM_SCRATCH/medixeval]
set -euo pipefail
# shellcheck disable=SC1091
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../in_container.sh"
medvlm_enter_container "$@"

MODEL="${1:?usage: medixeval.sh <model repo id or local path> [run_name]}"
RUN_NAME="${2:-}"
MEDIXEVAL_DIR="${MEDIXEVAL_DIR:-/pfs/lustrep1/projappl/project_465003400/MedixEval}"
WORK="${MEDIXEVAL_WORK:-$MEDVLM_SCRATCH/medixeval}"
TASKS="${TASKS:-llm rad_vqa slake_vqa path_vqa pmc_vqa pmc_vqa_hard}"
PHASES="${PHASES:-generate evaluate score}"
JUDGE_SERVER="${JUDGE_SERVER:-local}"
JUDGE_MODEL="${JUDGE_MODEL:-Qwen/Qwen3-14B}"
NUM_WORKERS="${NUM_WORKERS:-64}"

# One vLLM replica per TP GPUs, all behind one server (generation model first, then the local judge).
IFS=',' read -r -a gpus <<< "${HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
TP="${TP:-1}"
DP="${DP:-$(( ${#gpus[@]} / TP ))}"
export VLLM_MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
export VLLM_SERVE_ARGS="--data-parallel-size $DP ${VLLM_SERVE_ARGS:-}"
export VLLM_PORT="${VLLM_PORT:-$(( 20000 + ${SLURM_JOB_ID:-$$} % 20000 ))}"  # avoid clashes on shared nodes
mkdir -p "$PROJECT_DIR/logs/evaluation" "$WORK"
export VLLM_LOG_FILE="${VLLM_LOG_FILE:-$PROJECT_DIR/logs/evaluation/medixeval-${SLURM_JOB_ID:-$$}-vllm.log}"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export HF_HUB_READ_TIMEOUT=600 HF_HUB_CONNECTION_TIMEOUT=1200
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
[[ -n "${JUDGE_API_KEY:-}" && "$JUDGE_SERVER" == openrouter ]] && export OPENROUTER_API_KEY="$JUDGE_API_KEY"
ulimit -c 0  # crashing GPU workers otherwise dump ~12 GB core files

phase_args=()
for phase in $PHASES; do phase_args+=("--$phase" true); done
run_args=()
[[ -n "$RUN_NAME" ]] && run_args+=(--run_name "$RUN_NAME")

echo "medixeval model=$MODEL run=${RUN_NAME:-auto} tasks=[$TASKS] phases=[$PHASES] judge=$JUDGE_MODEL@$JUDGE_SERVER"
echo "  host=$(hostname) job=${SLURM_JOB_ID:-} gpus=${HIP_VISIBLE_DEVICES:-} tp=$TP dp=$DP port=$VLLM_PORT"
echo "  work=$WORK vllm_log=$VLLM_LOG_FILE $(date -Is)"

cd "$WORK"  # MedixEval writes results/, tmp/ and logs/ relative to cwd
# shellcheck disable=SC2086
python "$MEDIXEVAL_DIR/eval.py" \
  --config "$MEDIXEVAL_DIR/tasks.yaml" \
  --output_dir "$WORK/results" \
  --model "$MODEL" "${run_args[@]}" \
  --tasks $TASKS \
  "${phase_args[@]}" \
  --num_workers "$NUM_WORKERS" \
  --tensor_parallel_size "$TP" \
  --eval_model "$JUDGE_MODEL" \
  --judge_server "$JUDGE_SERVER" \
  ${JUDGE_API_KEY:+--judge_api_key "$JUDGE_API_KEY"}
echo "medixeval done $(date -Is)"
