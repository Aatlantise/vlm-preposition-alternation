"""Fill-in-the-blank test: score "The X is <prep> the Y." for every candidate preposition.

Writes one row per (item, condition, description, candidate) to
results/cloze/<model>/<condition>.csv, plus the exact prompts used to
results/cloze/<model>/<condition>.prompts.jsonl. Runs restricted with --items write
<condition>.partial.csv instead, which the analysis ignores.

Examples:
    python scripts/run_cloze.py --model qwen25vl-7b
    python scripts/run_cloze.py --model qwen25-7b-it --conditions text description
    python scripts/run_cloze.py --model smolvlm-256m-it --items i01 i04 --dry-run
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prepalt.data import (CANDIDATES, CONDITIONS, ROOT, condition_image, load_descriptions, load_items,
                          mismatch_map)
from prepalt.models import get_spec, load
from prepalt.scoring import Scorer

FIELDS = ["model", "hf_id", "family", "role", "fmt", "item_id", "condition", "desc_id",
          "candidate", "sentence", "logprob", "n_tokens"]


def default_conditions(spec):
    conds = ["text", "description"]
    if spec.has_vision:
        conds += ["image", "blank_image", "mismatched_image"]
    return conds


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--conditions", nargs="+", choices=list(CONDITIONS))
    ap.add_argument("--items", nargs="+", help="item ids to run (default: all)")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "cloze"))
    ap.add_argument("--seed", type=int, default=0, help="seed for the mismatched-image pairing")
    ap.add_argument("--dry-run", action="store_true", help="print the prompts without loading the model")
    args = ap.parse_args()

    spec = get_spec(args.model)
    conditions = args.conditions or default_conditions(spec)
    if not spec.has_vision and any(CONDITIONS[c][0] for c in conditions):
        raise SystemExit(f"{spec.key} is text-only; drop the image conditions")

    items = load_items()
    by_id = {it.item_id: it for it in items}
    mismatch = mismatch_map(items, seed=args.seed)
    if args.items:
        items = [by_id[i] for i in args.items]
    descriptions = load_descriptions()
    if "description" in conditions and not descriptions:
        print("No data/descriptions.csv yet: skipping the description condition", file=sys.stderr)
        conditions = [c for c in conditions if c != "description"]

    # (item, condition, desc_id, context) jobs
    jobs = []
    for cond in conditions:
        needs_image, uses_desc = CONDITIONS[cond]
        for it in items:
            if needs_image and not it.has_image:
                continue  # the four text-only items
            if uses_desc:
                for desc_id, text in descriptions.get(it.item_id, []):
                    jobs.append((it, cond, desc_id, text))
            else:
                jobs.append((it, cond, "", None))

    if args.dry_run:
        from transformers import AutoProcessor, AutoTokenizer
        proc = (AutoTokenizer if spec.kind == "causal" else AutoProcessor).from_pretrained(
            spec.tokenizer_id or spec.hf_id)
        scorer = Scorer(spec, model=None, proc=proc)
        for it, cond, desc_id, ctx in jobs[:6]:
            img = condition_image(it, cond, by_id, mismatch)
            print(f"--- {it.item_id} {cond} {desc_id}\n{scorer.prompt_text(it, img, ctx)!r}\n"
                  f"+ {spec.styled(it.sentence('in'))!r}")
        print(f"{len(jobs)} prompts x {len(CANDIDATES)} candidates")
        return

    # One file per model and condition, so conditions can be (re)run separately without
    # overwriting each other. Runs on a subset of items go to *.partial.csv, which the
    # analysis ignores.
    model_dir = Path(args.out_dir) / spec.key
    model_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".partial" if args.items else ""

    model, proc = load(spec)
    scorer = Scorer(spec, model, proc)
    t0 = time.time()
    done = 0
    for cond in conditions:
        cond_jobs = [j for j in jobs if j[1] == cond]
        if not cond_jobs:
            continue
        out_csv = model_dir / f"{cond}{suffix}.csv"
        out_prompts = model_dir / f"{cond}{suffix}.prompts.jsonl"
        with out_csv.open("w", newline="", encoding="utf-8") as fc, out_prompts.open("w", encoding="utf-8") as fp:
            writer = csv.DictWriter(fc, fieldnames=FIELDS)
            writer.writeheader()
            for it, _, desc_id, ctx in cond_jobs:
                img = condition_image(it, cond, by_id, mismatch)
                sentences = [spec.styled(it.sentence(c)) for c in CANDIDATES]
                prompt, scores = scorer.score(it, img, ctx, sentences)
                fp.write(json.dumps({"item_id": it.item_id, "condition": cond, "desc_id": desc_id,
                                     "prompt": prompt}) + "\n")
                for cand, sent, (lp, n) in zip(CANDIDATES, sentences, scores):
                    writer.writerow({"model": spec.key, "hf_id": spec.hf_id, "family": spec.family,
                                     "role": spec.role, "fmt": spec.fmt, "item_id": it.item_id,
                                     "condition": cond, "desc_id": desc_id, "candidate": cand,
                                     "sentence": sent, "logprob": f"{lp:.6f}", "n_tokens": n})
                done += 1
                if done % 20 == 0 or done == len(jobs):
                    print(f"{done}/{len(jobs)} prompts  {time.time() - t0:.0f}s", flush=True)
        print(f"Wrote {out_csv}", flush=True)


if __name__ == "__main__":
    main()
