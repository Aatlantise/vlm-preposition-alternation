"""Free production (VLMs, with the picture): sample answers to "Where is the X in relation to the Y?".

Mirrors the human task, where people described each picture freely. Samples are drawn
at temperature 1 with no top-k/top-p truncation, so their proportions estimate the
model's own distribution. Writes results/production/<model>.jsonl (one line per item).

Example:
    python scripts/run_production.py --model qwen25vl-7b --n-samples 50
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from prepalt.data import ROOT, load_image, load_items
from prepalt.models import get_spec, load
from prepalt.scoring import Scorer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n-samples", type=int, default=50)
    ap.add_argument("--batch", type=int, default=25, help="samples generated per call")
    ap.add_argument("--max-new-tokens", type=int, default=40)
    ap.add_argument("--items", nargs="+")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "production"))
    args = ap.parse_args()

    spec = get_spec(args.model)
    if not spec.has_vision:
        raise SystemExit("Free production is run for VLMs (with the picture) only")
    items = [it for it in load_items() if it.has_image]
    if args.items:
        items = [it for it in items if it.item_id in set(args.items)]

    torch.manual_seed(args.seed)
    model, proc = load(spec)
    scorer = Scorer(spec, model, proc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{spec.key}{'.partial' if args.items else ''}.jsonl"
    t0 = time.time()
    tmp_path = out_path.with_name(out_path.name + ".tmp")  # renamed when complete
    with tmp_path.open("w", encoding="utf-8") as f:
        for j, it in enumerate(items, 1):
            prompt, answers = scorer.generate(it, load_image(it.image_path), args.n_samples,
                                              max_new_tokens=args.max_new_tokens, batch=args.batch)
            f.write(json.dumps({"model": spec.key, "hf_id": spec.hf_id, "family": spec.family,
                                "item_id": it.item_id, "figure": it.figure, "ground": it.ground,
                                "question": it.production_question(), "prompt": prompt,
                                "numbers_masked": True, "seed": args.seed, "answers": answers}) + "\n")
            print(f"{j}/{len(items)} {it.item_id}  {time.time() - t0:.0f}s  e.g. {answers[0]!r}", flush=True)
    tmp_path.replace(out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
