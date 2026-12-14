#!/usr/bin/env bash
# Run the fill-in-the-blank test for every model in a GPU group, and free production for
# the VLMs in it. Models with finished results are skipped (FORCE=1 reruns them); a model
# that fails is logged and the rest continue.
#
#   bash scripts/run_all.sh l4      # fits a 24 GB L4 in bf16
#   bash scripts/run_all.sh a100    # needs ~40-80 GB
#   N_SAMPLES=50 bash scripts/run_all.sh l4
#
# Logs: results/logs/<model>.{cloze,production}.log
set -u
cd "$(dirname "$0")/.."

group="${1:?usage: run_all.sh l4|a100}"
n_samples="${N_SAMPLES:-50}"
force="${FORCE:-0}"

# text-only models (blank-filling only)
L4_TEXT="pali-nolora gemma-2b qwen25-3b-it qwen25-7b-it qwen3-8b llama31-8b llama31-8b-it"
# vision models (blank-filling + free production)
L4_VISION="paligemma-3b qwen25vl-3b qwen25vl-7b qwen3vl-8b gemma3-4b-pt gemma3-4b-it"
A100_TEXT="qwen25-32b-it"
A100_VISION="llama32v-11b llama32v-11b-it gemma3-12b-pt qwen25vl-32b"

case "$group" in
  l4)   text="$L4_TEXT";   vision="$L4_VISION" ;;
  a100) text="$A100_TEXT"; vision="$A100_VISION" ;;
  *) echo "unknown group: $group"; exit 1 ;;
esac

mkdir -p results/logs
failed=()

run() {  # run <model> <kind> <command...>
  local model="$1" kind="$2"; shift 2
  local log="results/logs/${model}.${kind}.log"
  echo "[$(date +%H:%M:%S)] ${model} ${kind}"
  if ! "$@" > "$log" 2>&1; then
    echo "    FAILED, see $log"; tail -3 "$log" | sed 's/^/    /'
    failed+=("${model}.${kind}")
  fi
}

for model in $text $vision; do
  if [[ "$force" != 1 && -f "results/cloze/${model}/text.csv" ]]; then
    echo "skip ${model} cloze (results exist)"
  else
    run "$model" cloze python scripts/run_cloze.py --model "$model"
  fi
done

for model in $vision; do
  if [[ "$force" != 1 && -f "results/production/${model}.jsonl" ]]; then
    echo "skip ${model} production (results exist)"
  else
    run "$model" production python scripts/run_production.py --model "$model" --n-samples "$n_samples"
  fi
done

python scripts/analyze.py > results/logs/analyze.log 2>&1 && tail -40 results/logs/analyze.log

if (( ${#failed[@]} )); then
  echo "Failed: ${failed[*]}"
  exit 1
fi
