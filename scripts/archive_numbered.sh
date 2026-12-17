#!/usr/bin/env bash
# One-off: Zhang's pictures used to be shown with their printed picture number, which some
# models took for the thing the arrow points to. This keeps those results as a complete copy in
# results/with_numbers/, and removes from results/ only the files that depend on the pictures,
# so that run_all.sh reruns them with the numbers masked. Text-only and blank-picture results
# don't change and stay. Run it once, from the repo root, before run_all.sh.
set -eu
cd "$(dirname "$0")/.."
dest=results/with_numbers
[[ -d results/cloze ]] || { echo "No results/cloze here"; exit 1; }
[[ ! -e "$dest" ]] || { echo "$dest already exists: nothing done"; exit 1; }

rm -rf "$dest.tmp"
mkdir -p "$dest.tmp"
for d in cloze cloze_control production arrow_check; do
  if [[ -d "results/$d" ]]; then
    cp -r "results/$d" "$dest.tmp/"
    diff -r "results/$d" "$dest.tmp/$d"  # stops here (set -e) if the copy is not exact
  fi
done
mv "$dest.tmp" "$dest"

removed=0
for f in results/cloze/*/{image,mismatched_image,nounfree_image}.{csv,prompts.jsonl} \
         results/cloze_control/*/{image,mismatched_image,nounfree_image}.{csv,prompts.jsonl} \
         results/production/*.jsonl results/arrow_check/*.{csv,jsonl}; do
  if [[ -f "$f" ]]; then rm "$f"; removed=$((removed + 1)); fi
done
echo "Copied the results to $dest and removed $removed picture-dependent files from results/"
