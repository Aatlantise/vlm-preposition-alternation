"""Sanity checks for chaley22/pali-captioning-lm-nolora, following the developer's advice.

Checks, each with and without a leading <bos>:
  1. Surprisal of the prefix tokens: "caption" should be close to 0 after <bos>.
  2. Most likely first tokens of a caption after "caption en\\n".
  3. Identical caption beginnings get identical surprisals ("a cat ..." vs "a woman ...").
  4. Agreement with the developer's reference surprisals (log_lm column of
     grounded-adp/en_groundedness.tsv, COCO captions): "a" as first word = 0.408, and
     whole-caption sums. Word-level values can differ slightly (trailing-whitespace
     correction), sums should not.
  5. Our item sentences in caption style vs. ordinary style.

Usage:
    python scripts/check_pali_nolora.py --reference ../grounded-adp/en_groundedness.tsv
"""

import argparse
import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from prepalt.models import get_spec, load

LN2 = math.log(2)


class LM:
    def __init__(self):
        self.spec = get_spec("pali-nolora")
        self.model, self.tok = load(self.spec)
        self.prefix = self.tok("caption en\n", add_special_tokens=False).input_ids

    def ids(self, text, bos):
        return ([self.tok.bos_token_id] if bos else []) + self.tok(text, add_special_tokens=False).input_ids

    @torch.no_grad()
    def logprobs(self, ids):
        x = torch.tensor([ids], device=self.model.device)
        return torch.log_softmax(self.model(input_ids=x).logits[0].float(), dim=-1)

    def surprisals(self, ids):
        """[(token, surprisal in nats)] for every token after the first."""
        lp = self.logprobs(ids)
        return [(self.tok.convert_ids_to_tokens(ids[i]), -lp[i - 1, ids[i]].item()) for i in range(1, len(ids))]

    def caption_surprisal(self, caption, bos, eos=False):
        """Total surprisal of a caption after the prefix, and per-token values."""
        cap = self.tok(caption, add_special_tokens=False).input_ids + ([self.tok.eos_token_id] if eos else [])
        ids = ([self.tok.bos_token_id] if bos else []) + self.prefix + cap
        s = self.surprisals(ids)[-len(cap):]
        return sum(v for _, v in s), s


def fmt(pairs):
    return " ".join(f"{t!s}({v:.2f})" for t, v in pairs)


def read_reference(path, n):
    """First n COCO captions from the reference file as (text, [(word, log_lm)])."""
    out, cur = [], None
    with open(path, encoding="utf-8") as f:
        # QUOTE_NONE: some words are bare quote characters
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if r["dataset"] != "coco":
                continue
            if r["sentence_idx"] == "0":
                if cur:
                    out.append(cur)
                    if len(out) == n:
                        break
                cur = []
            cur.append((r["word"], float(r["log_lm"])))
    return [(" ".join(w for w, _ in words), words) for words in out]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", help="path to grounded-adp/en_groundedness.tsv")
    ap.add_argument("--n-ref", type=int, default=50, help="reference captions to compare")
    args = ap.parse_args()
    lm = LM()

    print("\n1. Prefix surprisals (nats); 'caption' should be ~0 after <bos>")
    print("   with <bos>:   ", fmt(lm.surprisals(lm.ids("caption en\n", bos=True))))
    print("   without <bos>:", fmt(lm.surprisals(lm.ids("caption en\n", bos=False))), "(first token unscored)")

    print("\n2. Top 10 first tokens of a caption")
    for bos in (True, False):
        ids = ([lm.tok.bos_token_id] if bos else []) + lm.prefix
        lp = lm.logprobs(ids)[-1]
        top = torch.topk(lp, 10)
        print(f"   {'with' if bos else 'without'} <bos>:",
              " ".join(f"{lm.tok.convert_ids_to_tokens(i.item())!r}({-v.item():.2f})" for v, i in zip(*top)))

    print("\n3. Same beginning, same surprisals")
    for bos in (True, False):
        _, a = lm.caption_surprisal("a cat sitting on a couch", bos)
        _, b = lm.caption_surprisal("a woman sitting on a couch", bos)
        same = abs(a[0][1] - b[0][1]) < 1e-4
        print(f"   {'with' if bos else 'without'} <bos>: {'OK' if same else 'MISMATCH'}  {fmt(a[:3])} | {fmt(b[:3])}")

    if args.reference:
        refs = read_reference(args.reference, args.n_ref)
        print(f"\n4. Reference surprisals, first {len(refs)} COCO captions (nats)")
        print("   reference 'a' as first word: 0.408")
        for bos in (True, False):
            diffs, diffs_eos, first_a = [], [], None
            for text, words in refs:
                ref_sum = sum(v for _, v in words)
                ours, toks = lm.caption_surprisal(text, bos)
                ours_eos, _ = lm.caption_surprisal(text, bos, eos=True)
                diffs.append(ours - ref_sum)
                diffs_eos.append(ours_eos - ref_sum)
                if first_a is None and words[0][0] == "a":
                    first_a = toks[0][1]
            mad = sum(abs(d) for d in diffs) / len(diffs)
            mad_eos = sum(abs(d) for d in diffs_eos) / len(diffs_eos)
            print(f"   {'with' if bos else 'without'} <bos>: first 'a' = {first_a:.3f}; "
                  f"mean |our sum - reference sum| = {mad:.3f} (with EOS scored: {mad_eos:.3f})")
        text, words = refs[1] if len(refs) > 1 else refs[0]
        print(f"   e.g. reference: {fmt(words)}")
        print(f"        ours (<bos>): {fmt(lm.caption_surprisal(text, True)[1])}")

    print("\n5. An item sentence in caption style vs. ordinary style (total nats, with <bos>)")
    for s in ["the bow is on the candle", "The bow is on the candle.", "the bow is in the candle",
              "The bow is in the candle."]:
        print(f"   {lm.caption_surprisal(s, True)[0]:7.2f}  {s}")
    print(f"\n   bits = nats / {LN2:.4f}")


if __name__ == "__main__":
    main()
