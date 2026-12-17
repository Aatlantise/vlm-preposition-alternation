"""Arrow check (VLMs): does the model know which object the arrow points to?

The noun-free test asks about "the object the arrow points to", so a model at chance there may
be missing the arrow rather than the spatial relation. For all pictured items (main and
control set) this measures, per model:

  forced choice  log-probability of "The arrow points to the [figure]." vs. "... the [ground].",
                 with the picture and with a blank one (the baseline for word frequency and length)
  free answers   sampled answers to "What object is the arrow pointing to?" with the picture

Writes results/arrow_check/<model>.csv and <model>.answers.jsonl (*.partial.* with --items).

Example:
    python scripts/run_arrow_check.py --model qwen25vl-3b
"""

import argparse
import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from prepalt.data import ITEM_SETS, ROOT, blank_like, load_image, load_items
from prepalt.models import get_spec, load
from prepalt.scoring import Scorer

QUESTION = "What object is the arrow pointing to?"
FIELDS = ["model", "item_set", "item_id", "condition", "choice", "sentence", "logprob", "n_tokens"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=30)
    ap.add_argument("--items", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "arrow_check"))
    args = ap.parse_args()

    spec = get_spec(args.model)
    if not spec.has_vision:
        raise SystemExit("The arrow check is for VLMs only")
    items = [(name, it) for name, path in ITEM_SETS.items() for it in load_items(path) if it.has_image]
    if args.items:
        items = [(name, it) for name, it in items if it.item_id in set(args.items)]

    torch.manual_seed(args.seed)
    model, proc = load(spec)
    scorer = Scorer(spec, model, proc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".partial" if args.items else ""
    out_csv = out_dir / f"{spec.key}{suffix}.csv"
    out_ans = out_dir / f"{spec.key}{suffix}.answers.jsonl"
    tmp_csv, tmp_ans = [p.with_name(p.name + ".tmp") for p in (out_csv, out_ans)]
    t0 = time.time()
    with tmp_csv.open("w", newline="", encoding="utf-8") as fc, tmp_ans.open("w", encoding="utf-8") as fa:
        writer = csv.DictWriter(fc, fieldnames=FIELDS)
        writer.writeheader()
        for j, (item_set, it) in enumerate(items, 1):
            it = replace(it, question_override=QUESTION)
            own = load_image(it.image_path)
            choices = {"figure": it.figure, "ground": it.ground}
            sentences = [spec.styled(f"The arrow points to {noun}.") for noun in choices.values()]
            for cond, img in [("image", own), ("blank_image", blank_like(own))]:
                _, scores = scorer.score(it, img, None, sentences)
                for choice, sent, (lp, n) in zip(choices, sentences, scores):
                    writer.writerow(dict(model=spec.key, item_set=item_set, item_id=it.item_id, condition=cond,
                                         choice=choice, sentence=sent, logprob=f"{lp:.6f}", n_tokens=n))
            prompt, answers = scorer.generate(it, own, args.n_samples, max_new_tokens=args.max_new_tokens)
            fa.write(json.dumps({"model": spec.key, "item_set": item_set, "item_id": it.item_id,
                                 "figure": it.figure, "ground": it.ground, "prompt": prompt,
                                 "numbers_masked": True, "seed": args.seed, "answers": answers}) + "\n")
            if j % 10 == 0 or j == len(items):
                print(f"{j}/{len(items)}  {time.time() - t0:.0f}s  {it.figure}: {answers[0]!r}", flush=True)
    tmp_ans.replace(out_ans)
    tmp_csv.replace(out_csv)  # last: run_all.sh takes this file as "done"
    print(f"Wrote {out_csv} and {out_ans}")


if __name__ == "__main__":
    main()
