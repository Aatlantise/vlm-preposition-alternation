"""Compare model results with the human in/on data.

The human data count IN = in/inside/within and ON = on (Zhang 2013, p. 29); both model
measures follow that.

Cloze (results/cloze/<model>/<condition>.csv; *.partial.csv skipped):
    p_IN_closed  = (P(in) + P(inside)) / (P(in) + P(inside) + P(on))   main measure,
                   compared with human in_ratio ("within" is not among the candidates)
    p_in_closed  = P(in) / (P(in) + P(on))       the bare-word version, for comparison
    p_in_open, p_on_open, p_other_open           softmax over all candidates
    Scores from several descriptions of an item are averaged.

    Condition nounfree_image uses one sentence for every item ("The object the arrow points
    to is ___ the other object."), so a correlation with people can only come from the picture.
    nounfree_blank is its baseline: there p barely varies, and its correlation means nothing.

    Paired comparisons on the same items (cloze_paired.csv, main measure): each VLM's own
    image vs. text-only and the two image controls, and every pair of models in a family
    on the text-only condition, as differences in Spearman with paired bootstrap CIs.

Control pictures (results/cloze_control/, same format): 43 pictures English speakers describe
    consistently with IN (16) or ON (27) (Zhang 2013). control_summary.csv has the AUC of
    p_IN_closed for IN vs. ON pictures; control_paired.csv the differences between conditions.

Production (results/production/<model>.jsonl; *.partial.jsonl skipped):
    Each answer is coded by the preposition introducing the ground noun ("the crack in the
    cup is on the handle" -> in); see code_answer. Shares are the proportion of answers
    using IN or ON, the way the human columns count participants; model_in_ratio =
    IN / (IN + ON). Every coded answer, with the matched phrase, is written out for
    manual checking.

Human ceiling (human_ceiling.csv): the highest correlation a model could expect, given the
noise in 28 people's answers per item.

Agreement (agreement_matrix.csv, agreement_pairs.csv): Spearman between every pair of
model-condition columns (blank-filling p_IN_closed, free-production model_in_ratio) and the
human in_ratio, on the pictured items: e.g. a VLM with vs. without its picture, a VLM vs.
its text-only partner, production vs. blank-filling. agreement_convergence.csv tests whether
VLMs agree more with each other given the right picture than in each other condition.

Writes <out-dir>/{cloze_items,cloze_summary,cloze_paired,control_items,
control_summary,control_paired,production_items,
production_answers,production_summary,human_ceiling,agreement_matrix,agreement_pairs,
agreement_convergence}.csv
(default out-dir: results/analysis).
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
                         mae=np.abs(x - y).mean(),
                         mean_pred=x.mean(),     # the model's overall lean towards "in"
                         mean_human=y.mean()))
    return pd.DataFrame(rows)


def human_ceiling(items, n_sim=2000, seed=0):
    """How well the human in_ratios could correlate with anything, given 28 people per item.

    Each item's in/on counts are resampled binomially; the Spearman correlation between two
    resampled sets estimates the reliability of the ratios, and its square root the highest
    correlation a model could expect with the observed ratios.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for name, sub in [("all items", items), ("pictured items", items[items.image_path.notna()])]:
        n = (sub.in_count + sub.on_count).to_numpy()
        p = sub.in_ratio.to_numpy()
        rel = np.mean([spearman(rng.binomial(n, p) / n, rng.binomial(n, p) / n) for _ in range(n_sim)])
        rows.append(dict(items=name, n_items=len(sub), reliability=rel, ceiling=np.sqrt(rel)))
    return pd.DataFrame(rows)


def paired_diff(a, b, h, n_boot=2000, seed=0):
    """Spearman(a, h) - Spearman(b, h) on the same items, with a paired bootstrap 95% CI."""
    rng = np.random.default_rng(seed)
    d = spearman(a, h) - spearman(b, h)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, len(h), len(h))
        boots.append(spearman(a[i], h[i]) - spearman(b[i], h[i]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d, lo, hi


def paired_comparisons(per_item):
    """Within each VLM: own image vs. text-only and vs. the two image controls.
    Within each family: every pair of models on the text-only condition."""
    w = per_item.pivot_table(index=["model", "family", "item_id"], columns="condition",
                             values="p_IN_closed").reset_index()
    w = w.merge(per_item[["item_id", "in_ratio"]].drop_duplicates(), on="item_id")
    rows = []
    if "image" in w:
        for model, g in w.dropna(subset=["image"]).groupby("model"):
            h = g.in_ratio.to_numpy()
            for other in ["text", "mismatched_image", "blank_image"]:
                if other in g and g[other].notna().all():
                    d, lo, hi = paired_diff(g.image.to_numpy(), g[other].to_numpy(), h)
                    rows.append(dict(comparison="image effect", family=g.family.iloc[0], a=f"{model}: image",
                                     b=f"{model}: {other}", n_items=len(g), diff=d, lo=lo, hi=hi))
    text = w.dropna(subset=["text"])
    for family, g in text.groupby("family"):
        models = sorted(g.model.unique())
        for i, ma in enumerate(models):
            for mb in models[i + 1:]:
                ga = g[g.model == ma].set_index("item_id")
                gb = g[g.model == mb].set_index("item_id")
                common = ga.index.intersection(gb.index)
                d, lo, hi = paired_diff(ga.loc[common, "text"].to_numpy(), gb.loc[common, "text"].to_numpy(),
                                        ga.loc[common, "in_ratio"].to_numpy())
                rows.append(dict(comparison="model pair, text only", family=family, a=ma, b=mb,
                                 n_items=len(common), diff=d, lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    out["excludes_0"] = (out.lo > 0) | (out.hi < 0)
    return out


def load_cloze(cloze_dir):
    """One row per model x condition x item (x description) with the preposition measures,
    and the key columns; (None, None) if there are no results."""
    files = sorted(f for f in cloze_dir.glob("*/*.csv") if not f.name.endswith(".partial.csv"))
    if not files:
        return None, None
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
    log_IN = np.logaddexp(lp["in"], lp["inside"])  # Zhang's IN class: in + inside (+ within)
    lp["p_IN_closed"] = 1 / (1 + np.exp(lp["on"] - log_IN))
    return lp, keys


def analyze_cloze(items, cloze_dir, out_dir):
    lp, keys = load_cloze(cloze_dir)
    if lp is None:
        print("No cloze results found")
        return

    measures = ["p_IN_closed", "p_in_closed", "p_in_open", "p_on_open", "p_other_open"]
    per_item = (lp.groupby(keys[:-1])[measures].mean().reset_index()
                .merge(items[["item_id", "frame", "in_ratio", "in_share", "on_share"]], on="item_id"))
    per_item.to_csv(out_dir / "cloze_items.csv", index=False)
    group = ["model", "family", "role", "fmt", "condition"]
    summary = pd.concat([summarize(per_item, col, "in_ratio", group).assign(measure=col)
                         for col in ("p_IN_closed", "p_in_closed")], ignore_index=True)
    summary.to_csv(out_dir / "cloze_summary.csv", index=False)
    print("\nCloze: P(IN) / (P(IN) + P(on)) vs human in_ratio, IN = in + inside (main measure)")
    print(summary[summary.measure == "p_IN_closed"].drop(columns="measure").round(3).to_string(index=False))
    print("(cloze_summary.csv also has the bare in-vs-on measure, p_in_closed)")

    paired = paired_comparisons(per_item)
    paired.to_csv(out_dir / "cloze_paired.csv", index=False)
    print("\nCloze, paired differences in Spearman (a - b, same items, 95% bootstrap CI)")
    print(paired.round(3).to_string(index=False))


# ----------------------------------------------------------------------------- production
# An answer is coded by the preposition that introduces the ground noun phrase, e.g.
# "the crack in the cup is located on the handle" -> "in" (cup is the ground). Boilerplate
# such as "based on the image" or "in the picture" never matches, because it does not lead
# to the ground noun. A part of the ground may intervene: "on the side of the mug" -> "on".
# The first such preposition in the answer counts; answers without one are uncodable.

# Other words for the ground object itself (not its parts), keyed by the ground's head noun.
GROUND_SYNONYMS = {
    "candle": ["candlestick"], "river": ["water", "sea", "ocean", "wave", "lake"],
    "cup": ["mug", "teacup"], "mouth": ["lip"], "ear": ["earlobe", "lobe"],
    "chair": ["seat"], "armchair": ["chair", "seat", "couch", "sofa"], "hand": ["palm"],
    "board": ["wood", "plank"], "pants": ["trousers", "jeans"], "road": ["street", "highway"],
    "street": ["road"], "rectangle": ["square", "box", "frame"],
    "field": ["grass", "meadow", "garden"], "lake": ["water"],
    "plane": ["airplane", "aeroplane", "aircraft", "jet"], "boat": ["ship", "sailboat", "vessel"],
    "canoe": ["boat", "kayak"], "stone": ["tablet", "rock", "slab"], "forehead": ["brow"],
}
PREPOSITIONS = ["on top of", "in front of", "next to", "inside of", "inside", "into", "within",
                "onto", "upon", "on", "in", "at", "through", "from", "underneath", "under",
                "beneath", "below", "over", "above", "around", "near", "by", "along", "against",
                "beside", "across", "between", "behind", "off", "to"]  # longest first
# Zhang's (2013, p. 29) categories: IN = in, inside, within; ON = on only. Everything else
# (onto, upon, on top of, into, at, ...) is OTHER, as in the human data.
IN_CLASS, ON_CLASS = {"in", "inside", "inside of", "within"}, {"on"}
_DET = r"(?:(?:the|a|an|his|her|its|their|this|that|some|one|two)\s+)?"
_MOD = r"(?:(?!image\b|picture\b|drawing\b|illustration\b|photo\b|scene\b)[a-z'-]+\s+){0,2}?"
_PREP = "|".join(re.escape(p) for p in PREPOSITIONS)


def auc(p, is_in):
    """Chance that a random IN picture gets a higher p than a random ON picture (ties = 1/2)."""
    r = pd.Series(p).rank().to_numpy()
    n1, n0 = is_in.sum(), (~is_in).sum()
    return (r[is_in].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def analyze_control(control, cloze_dir, out_dir, n_boot=2000, seed=0):
    """Positive control: do models separate the clear IN pictures from the clear ON ones?"""
    lp, keys = load_cloze(cloze_dir)
    if lp is None:
        print("\nNo control-picture results found")
        return
    per_item = (lp.groupby(keys[:-1])[["p_IN_closed", "p_in_closed", "p_other_open"]].mean().reset_index()
                .merge(control[["item_id", "frame", "human_class"]], on="item_id"))
    per_item.to_csv(out_dir / "control_items.csv", index=False)

    rng = np.random.default_rng(seed)
    is_in = control.set_index("item_id").human_class.eq("IN")
    ids_in, ids_on = np.flatnonzero(is_in), np.flatnonzero(~is_in)
    # the same resampled pictures (stratified by class) for every model and condition
    draws = [np.concatenate([rng.choice(ids_in, len(ids_in)), rng.choice(ids_on, len(ids_on))])
             for _ in range(n_boot)]
    y = is_in.to_numpy()
    rows, paired = [], []
    for model, g in per_item.groupby("model"):
        w = g.pivot_table(index="item_id", columns="condition", values="p_IN_closed").reindex(is_in.index)
        boots = {}
        for cond in w:
            p = w[cond].to_numpy()
            if np.isnan(p).any():
                print(f"Skipping {model} {cond}: not all control pictures were scored")
                continue
            boots[cond] = np.array([auc(p[i], y[i]) for i in draws])
            lo, hi = np.percentile(boots[cond], [2.5, 97.5])
            rows.append(dict(model=model, condition=cond, n_in=y.sum(), n_on=(~y).sum(), auc=auc(p, y),
                             lo=lo, hi=hi, acc_in=(p[y] > .5).mean(), acc_on=(p[~y] < .5).mean(),
                             mean_p_in_pics=p[y].mean(), mean_p_on_pics=p[~y].mean()))
        for a, b in [("image", "text"), ("image", "mismatched_image"), ("image", "blank_image"),
                     ("nounfree_image", "nounfree_blank")]:
            if a in boots and b in boots:
                d = boots[a] - boots[b]
                lo, hi = np.percentile(d, [2.5, 97.5])
                paired.append(dict(model=model, comparison=f"{a} - {b}",
                                   diff=auc(w[a].to_numpy(), y) - auc(w[b].to_numpy(), y), lo=lo, hi=hi,
                                   excludes_0=lo > 0 or hi < 0))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "control_summary.csv", index=False)
    print("\nControl pictures: separating clear IN from clear ON (AUC of p_IN_closed, 0.5 = chance)")
    print("(acc_in / acc_on = share of IN / ON pictures on the right side of 0.5)")
    print(summary.round(3).to_string(index=False))
    if paired:
        paired = pd.DataFrame(paired)
        paired.to_csv(out_dir / "control_paired.csv", index=False)
        print("\nControl pictures, paired differences in AUC (95% bootstrap CI)")
        print(paired.round(3).to_string(index=False))


def ground_pattern(ground):
    head = re.sub(r"^(the|a|an|his|her)\s+", "", ground.lower()).split()[-1]
    head = re.sub(r"'s$", "", head)
    nouns = [head] + GROUND_SYNONYMS.get(head, [])
    alt = "|".join(re.escape(n) for n in nouns)
    return re.compile(rf"\b({_PREP})\s+{_DET}(?:{_MOD}of\s+{_DET})?{_MOD}(?:{alt})(?:e?s)?\b")


# Phrases that echo the question ("Where is the X in relation to the Y?") rather than
# answer it; masked so that "in relation to the cup" is not coded as "to".
_ECHO = re.compile(r"\b(?:(?:in )?relation (?:to|with)|relative to|with (?:respect|regard) to|compared to)\b")


def code_answer(answer, pattern):
    text = answer.lower().replace("*", "").replace("\n", " ")
    text = _ECHO.sub(" ~ ", text)
    m = pattern.search(text)
    return (m.group(1), m.group(0)) if m else (None, None)


def analyze_production(items, prod_dir, out_dir):
    files = sorted(f for f in prod_dir.glob("*.jsonl") if not f.name.endswith(".partial.jsonl"))
    if not files:
        print("No production results found")
        return
    patterns = {r.item_id: ground_pattern(r.ground) for r in items.itertuples()}
    coded = []
    for f in files:
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            for k, a in enumerate(r["answers"]):
                prep, match = code_answer(a, patterns[r["item_id"]])
                coded.append(dict(model=r["model"], family=r["family"], item_id=r["item_id"], sample=k,
                                  answer=a, preposition=prep, matched=match,
                                  codable=prep is not None,
                                  model_IN=prep in IN_CLASS, model_ON=prep in ON_CLASS))
    ans = pd.DataFrame(coded)
    ans.to_csv(out_dir / "production_answers.csv", index=False)

    flags = ["codable", "model_IN", "model_ON"]
    per_item = ans.groupby(["model", "family", "item_id"])[flags].mean().reset_index()
    i, o = per_item["model_IN"], per_item["model_ON"]
    per_item["model_in_ratio"] = i / (i + o)  # NaN when no answer used either
    per_item = per_item.merge(items[["item_id", "frame", "in_ratio", "in_share", "on_share"]], on="item_id")
    per_item.to_csv(out_dir / "production_items.csv", index=False)

    summary = summarize(per_item, "model_in_ratio", "in_ratio", ["model", "family"])
    coverage = ans.groupby("model").codable.mean().rename("codable")
    summary = summary.merge(coverage, on="model")
    summary.to_csv(out_dir / "production_summary.csv", index=False)
    print("\nProduction: in/(in+on) of the preposition before the ground noun vs human in_ratio")
    print("(codable = share of answers with a preposition before the ground noun)")
    print(summary.round(3).to_string(index=False))


def mean_agreement(x):
    """Mean Spearman over all pairs of columns of an items x models array."""
    r = np.corrcoef(pd.DataFrame(x).rank().to_numpy(), rowvar=False)
    return r[np.triu_indices_from(r, 1)].mean()


def picture_convergence(w, n_boot=5000, seed=0):
    """Do VLMs agree more with each other given the right picture than in the other conditions?

    Difference in mean between-VLM agreement (image - other), with a paired bootstrap CI over
    items. The models are treated as fixed, so the CI does not cover other VLMs; the rows that
    leave one model out show how far the result depends on any single one.
    """
    vlms = sorted(n.split(":")[0] for n in w.columns if n.endswith(":image"))
    if len(vlms) < 3:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for left_out in [None] + vlms:
        use = [m for m in vlms if m != left_out]
        for other in ["text", "mismatched_image", "blank_image"]:
            if any(f"{m}:{other}" not in w for m in use):
                continue
            d = w[[f"{m}:image" for m in use] + [f"{m}:{other}" for m in use]].dropna().to_numpy()
            a, b = d[:, :len(use)], d[:, len(use):]
            boots = []
            for _ in range(n_boot):
                i = rng.integers(0, len(d), len(d))
                boots.append(mean_agreement(a[i]) - mean_agreement(b[i]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(left_out=left_out or "(none)", comparison=f"image - {other}", n_items=len(d),
                             image=mean_agreement(a), other=mean_agreement(b),
                             diff=mean_agreement(a) - mean_agreement(b), lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    out["excludes_0"] = (out.lo > 0) | (out.hi < 0)
    return out


def model_agreement(items, out_dir):
    """How far models agree with each other, item by item, on the pictured items.

    Each column is one model in one condition (p_IN_closed), or one VLM's free production
    (model_in_ratio), plus the human in_ratio. Spearman over the items both columns have.
    """
    pictured = set(items.loc[items.image_path.notna(), "item_id"])
    cols = {}
    f = out_dir / "cloze_items.csv"
    if f.exists():
        c = pd.read_csv(f)
        c = c[c.condition != "nounfree_blank"]  # same text, nothing to see: no item differences
        for (model, cond), g in c.groupby(["model", "condition"]):
            cols[f"{model}:{cond}"] = g.set_index("item_id").p_IN_closed
    f = out_dir / "production_items.csv"
    if f.exists():
        p = pd.read_csv(f)
        for model, g in p.groupby("model"):
            cols[f"{model}:production"] = g.set_index("item_id").model_in_ratio
    if not cols:
        return
    cols["human"] = items.set_index("item_id").in_ratio
    w = pd.DataFrame(cols)
    w = w[w.index.isin(pictured)]
    w.corr(method=lambda a, b: spearman(a, b)).to_csv(out_dir / "agreement_matrix.csv")

    names = list(w.columns)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = w[[a, b]].dropna()
            ma, ca = a.split(":") if ":" in a else (a, "")
            mb, cb = b.split(":") if ":" in b else (b, "")
            if "human" in (a, b):
                kind = "with human"
            elif ma == mb:
                kind = f"same model: {ca} vs {cb}"
            elif ca == cb:
                kind = f"different models: {ca}"
            else:
                kind = "different models and conditions"
            rows.append(dict(a=a, b=b, kind=kind, n_items=len(d),
                             spearman=spearman(d[a], d[b]) if len(d) > 2 else np.nan))
    pairs = pd.DataFrame(rows)
    pairs.to_csv(out_dir / "agreement_pairs.csv", index=False)

    print("\nAgreement between models (Spearman on the pictured items; agreement_pairs.csv)")
    same = pairs[pairs.kind.str.startswith("same model")].copy()
    same["model"] = same.a.str.split(":").str[0]
    same["conditions"] = same.kind.str.replace("same model: ", "")
    same["conditions"] = same.kind.str.replace("same model: ", "")
    key = ["image vs text", "image vs mismatched_image", "blank_image vs image", "image vs production"]
    table = same.pivot_table(index="model", columns="conditions", values="spearman")
    print(table[[k for k in key if k in table]].round(2).to_string())

    vlms = {n.split(":")[0] for n in names if n.endswith(":image")}
    between = pairs[pairs.kind.str.startswith("different models: ")].copy()
    between["models"] = np.where(between.a.str.split(":").str[0].isin(vlms)
                                 & between.b.str.split(":").str[0].isin(vlms),
                                 "VLM pairs", "pairs with a text-only model")
    print("\nAgreement between different models in the same condition:")
    print(between.groupby(["kind", "models"]).spearman.agg(["mean", "min", "max", "count"])
          .round(2).to_string())

    conv = picture_convergence(w)
    if len(conv):
        conv.to_csv(out_dir / "agreement_convergence.csv", index=False)
        print("\nMean agreement between VLMs, image - other condition (95% bootstrap CI over items)")
        print(conv.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--out-dir", help="default: <results>/analysis")
    args = ap.parse_args()
    results = Path(args.results)
    out_dir = Path(args.out_dir) if args.out_dir else results / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = pd.read_csv(ROOT / "data" / "items.csv")

    ceiling = human_ceiling(items)
    ceiling.to_csv(out_dir / "human_ceiling.csv", index=False)
    print("Human noise ceiling (binomial resampling of each item's in/on counts)")
    print(ceiling.round(3).to_string(index=False))
    analyze_cloze(items, results / "cloze", out_dir)
    control_csv = ROOT / "data" / "control_items.csv"
    if control_csv.is_file():
        analyze_control(pd.read_csv(control_csv), results / "cloze_control", out_dir)
    analyze_production(items, results / "production", out_dir)
    model_agreement(items, out_dir)


if __name__ == "__main__":
    main()
