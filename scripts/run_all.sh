#!/usr/bin/env bash

# The Slurm settings are in submit_l4.sh and submit_a100.sh, which call
# this script: sbatch one of those, not this file.

# sbatch runs a copy of this script from Slurm's spool directory, so $0 doesn't point into the
# repo: use the directory the job was submitted from (submit from the repo root).
repo="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$repo" || { echo "cannot cd to $repo"; exit 1; }
if [[ -f env.sh ]]; then source env.sh; else echo "No env.sh in $repo: using the current environment"; fi
cd "$repo" || exit 1  # env.sh may change directory
if [[ ! -f scripts/run_cloze.py ]]; then
  echo "Not in the repo root ($(pwd)): submit with sbatch from the repo root"; exit 1
fi
if ! mkdir -p results/logs; then
  echo "Cannot write results/ in $(pwd)"; exit 1
fi
echo "Running in $(pwd) with $(command -v python); HF_HOME=${HF_HOME:-unset}"

# Run the fill-in-the-blank test for every model in a GPU group (on the main items and on
# the control pictures), and free production and the arrow check for the VLMs in it. Only conditions without
# finished results are run (FORCE=1 reruns everything); a model that fails is logged and
# the rest continue.
#
#   bash scripts/run_all.sh l4        # up to 8B; fits a 24 GB L4 in bf16
#   bash scripts/run_all.sh a100      # 11B-32B; the 32B models need about 80 GB
#   N_SAMPLES=50 bash scripts/run_all.sh l4
#
# Logs: results/logs/<model>.{cloze,cloze_control,production,arrow_check}.log
# (a rerun for missing conditions is appended to the model's existing log)
set -u

group="${1:?usage: run_all.sh l4|a100}"
n_samples="${N_SAMPLES:-50}"
force="${FORCE:-0}"

# text-only models (blank-filling only)
L4_TEXT="pali-nolora gemma-2b qwen25-3b-it qwen25-7b-it qwen3-8b llama31-8b llama31-8b-it"
# vision models (blank-filling + free production)
L4_VISION="paligemma-3b qwen25vl-3b qwen25vl-7b qwen3vl-8b gemma3-4b-pt gemma3-4b-it"
A100_TEXT="llama31-8b-it-nosys llama31-8b-it-plain qwen25-32b-it"
A100_VISION="llama32v-11b llama32v-11b-it gemma3-12b-pt qwen25vl-32b"
# chat models without the chat format: blank-filling on the main items only. Each runs on the same
# server as its chat version, because scores differ slightly between GPU types.
L4_PLAIN_TEXT="qwen25-3b-it-plain qwen25-7b-it-plain qwen3-8b-plain"
L4_PLAIN_VISION="qwen25vl-3b-plain qwen25vl-7b-plain qwen3vl-8b-plain gemma3-4b-it-plain"
A100_PLAIN_TEXT="qwen25-32b-it-plain"
A100_PLAIN_VISION="qwen25vl-32b-plain llama32v-11b-it-plain"

case "$group" in
  l4)   text="$L4_TEXT";   vision="$L4_VISION"
        plain_text="$L4_PLAIN_TEXT";   plain_vision="$L4_PLAIN_VISION" ;;
  a100) text="$A100_TEXT"; vision="$A100_VISION"
        plain_text="$A100_PLAIN_TEXT"; plain_vision="$A100_PLAIN_VISION" ;;
  *) echo "unknown group: $group"; exit 1 ;;
esac

TEXT_CONDITIONS="text"
VISION_CONDITIONS="text image blank_image mismatched_image nounfree_image nounfree_blank"
PLAIN_VISION_CONDITIONS="text image blank_image mismatched_image"

failed=()

run() {  # run <model> <kind> <command...>
  local model="$1" kind="$2"; shift 2
  local log="results/logs/${model}.${kind}.log"
  echo "[$(date +%H:%M:%S)] ${model} ${kind}"
  if ! "$@" >> "$log" 2>&1; then
    echo "    FAILED, see $log"; tail -3 "$log" | sed 's/^/    /'
    failed+=("${model}.${kind}")
  fi
}

# only when missing or out of date, so that two jobs at once don't rewrite it under each other
[[ data/control_items.csv -nt scripts/build_control_items.py ]] || python scripts/build_control_items.py || { echo "Cannot build the control items"; exit 1; }

# A condition counts as done when its file exists: files are written under a temporary name
# and renamed when complete, so a preempted job leaves no false finish.
for model in $text $vision $plain_text $plain_vision; do
  conditions="$TEXT_CONDITIONS"; item_sets="overlap control"
  [[ " $vision " == *" $model "* ]] && conditions="$VISION_CONDITIONS"
  [[ " $plain_vision " == *" $model "* ]] && conditions="$PLAIN_VISION_CONDITIONS"
  [[ " $plain_text $plain_vision " == *" $model "* ]] && item_sets="overlap"
  for item_set in $item_sets; do
    kind=cloze; [[ "$item_set" == control ]] && kind=cloze_control
    todo=""
    for c in $conditions; do
      [[ "$force" != 1 && -f "results/${kind}/${model}/${c}.csv" ]] || todo+=" $c"
    done
    if [[ -z "$todo" ]]; then
      echo "skip ${model} ${kind} (results exist)"
    else
      # $todo is unquoted on purpose: one argument per condition
      run "$model" "$kind" python scripts/run_cloze.py --model "$model" --item-set "$item_set" --conditions $todo
    fi
  done
done

for model in $vision; do
  if [[ "$force" != 1 && -f "results/production/${model}.jsonl" ]]; then
    echo "skip ${model} production (results exist)"
  else
    run "$model" production python scripts/run_production.py --model "$model" --n-samples "$n_samples"
  fi
done

for model in $vision; do
  if [[ "$force" != 1 && -f "results/arrow_check/${model}.csv" ]]; then
    echo "skip ${model} arrow_check (results exist)"
  else
    run "$model" arrow_check python scripts/run_arrow_check.py --model "$model"
  fi
done

python scripts/analyze.py > results/logs/analyze.log 2>&1 && tail -40 results/logs/analyze.log

if (( ${#failed[@]} )); then
  echo "Failed: ${failed[*]}"
  exit 1
fi
