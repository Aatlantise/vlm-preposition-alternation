"""Compare model results with the human in/on data.

Cloze (results/cloze/<model>/<condition>.csv; *.partial.csv skipped):
    p_in_closed  = P(in) / (P(in) + P(on))       compared with human in_ratio
    p_in_open, p_on_open, p_other_open           softmax over all candidates
    Scores from several descriptions of an item are averaged.

Production (results/production/<model>.jsonl; *.partial.jsonl skipped):
    Each answer's first sentence is checked for "in" and "on" (strict: the bare words;
    lenient: also inside/into/within and onto/upon). Shares are the proportion of answers
    using each, the way the human columns count participants. in_ratio = in / (in + on).
    Every coded answer is written out for manual checking.

Writes results/analysis/{cloze_items,cloze_summary,production_items,production_answers,
production_summary}.csv.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())


def summarize(df, pred_col, human_col, keys, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(keys):
        g = g.dropna(subset=[pred_col, human_col])
        x, y = g[pred_col].to_numpy(), g[human_col].to_numpy()
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(x), len(x))
            if np.ptp(x[idx]) > 0 and np.ptp(y[idx]) > 0:
                boots.append(spearman(x[idx], y[idx]))
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                         n_items=len(g),
                         spearman=spearman(x, y),
                         spearman_lo=np.percentile(boots, 2.5) if boots else np.nan,
                         spearman_hi=np.percentile(boots, 97.5) if boots else np.nan,
                         pearson=np.corrcoef(x, y)[0, 1] if len(g) > 2 else np.nan,
                         mae=np.abs(x - y).mean()))
    return pd.DataFrame(rows)


def analyze_cloze(items, cloze_dir, out_dir):
    files = sorted(f for f in cloze_dir.glob("*/*.csv") if not f.name.endswith(".partial.csv"))
    if not files:
        print("No cloze results found")
        return
    df = pd.concat([pd.read_csv(f, keep_default_na=False) for f in files], ignore_index=True)
    df["logprob"] = df["logprob"].astype(float)
    keys = ["model", "family", "role", "fmt", "condition", "item_id", "desc_id"]

    lp = df.pivot_table(index=keys, columns="candidate", values="logprob").reset_index()
    cands = [c for c in lp.columns if c not in keys]
    m = lp[cands].to_numpy()
    open_p = np.exp(m - m.max(axis=1, keepdims=True))
    open_p /= open_p.sum(axis=1, keepdims=True)
    ci, co = cands.index("in"), cands.index("on")
    lp["p_in_open"], lp["p_on_open"] = open_p[:, ci], open_p[:, co]
    lp["p_other_open"] = 1 - lp["p_in_open"] - lp["p_on_open"]
    lp["p_in_closed"] = 1 / (1 + np.exp(lp["on"] - lp["in"]))

    per_item = (lp.groupby(keys[:-1])[["p_in_closed", "p_in_open", "p_on_open", "p_other_open"]]
                .mean().reset_index()
                .merge(items[["item_id", "frame", "in_ratio", "in_share", "on_share"]], on="item_id"))
    per_item.to_csv(out_dir / "cloze_items.csv", index=False)
    summary = summarize(per_item, "p_in_closed", "in_ratio", ["model", "family", "role", "fmt", "condition"])
    summary.to_csv(out_dir / "cloze_summary.csv", index=False)
    print("\nCloze: p_in_closed vs human in_ratio")
    print(summary.round(3).to_string(index=False))


IN_STRICT, ON_STRICT = r"\bin\b", r"\bon\b"
IN_LENIENT, ON_LENIENT = r"\b(in|inside|into|within)\b", r"\b(on|onto|upon)\b"


def first_sentence(text):
    return re.split(r"(?<=[.!?])\s", text.strip(), maxsplit=1)[0]


def analyze_production(items, prod_dir, out_dir):
    files = sorted(f for f in prod_dir.glob("*.jsonl") if not f.name.endswith(".partial.jsonl"))
    if not files:
        print("No production results found")
        return
    coded = []
    for f in files:
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            for k, a in enumerate(r["answers"]):
                s = first_sentence(a).lower()
                coded.append(dict(model=r["model"], family=r["family"], item_id=r["item_id"], sample=k,
                                  answer=a, first_sentence=s,
                                  in_strict=bool(re.search(IN_STRICT, s)), on_strict=bool(re.search(ON_STRICT, s)),
                                  in_lenient=bool(re.search(IN_LENIENT, s)), on_lenient=bool(re.search(ON_LENIENT, s))))
    ans = pd.DataFrame(coded)
    ans.to_csv(out_dir / "production_answers.csv", index=False)

    flags = ["in_strict", "on_strict", "in_lenient", "on_lenient"]
    per_item = ans.groupby(["model", "family", "item_id"])[flags].mean().reset_index()
    for mode in ("strict", "lenient"):
        i, o = per_item[f"in_{mode}"], per_item[f"on_{mode}"]
        per_item[f"in_ratio_{mode}"] = i / (i + o)  # NaN when no answer used either
    per_item = per_item.merge(items[["item_id", "frame", "in_ratio", "in_share", "on_share"]], on="item_id")
    per_item.to_csv(out_dir / "production_items.csv", index=False)

    rows = []
    for mode in ("strict", "lenient"):
        s = summarize(per_item, f"in_ratio_{mode}", "in_ratio", ["model", "family"])
        s.insert(2, "coding", mode)
        rows.append(s)
    summary = pd.concat(rows, ignore_index=True)
    summary.to_csv(out_dir / "production_summary.csv", index=False)
    print("\nProduction: in/(in+on) in sampled answers vs human in_ratio")
    print(summary.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    results = Path(args.results)
    out_dir = results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(ROOT / "data" / "items.csv")
    analyze_cloze(items, results / "cloze", out_dir)
    analyze_production(items, results / "production", out_dir)


if __name__ == "__main__":
    main()
