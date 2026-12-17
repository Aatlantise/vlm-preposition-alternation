"""Compare model results with the human in/on data.

Main analysis: plain format. The sentence follows the picture directly for every model, with no
    chat format; chat models are represented by their -plain runs. Robustness check: "own format",
    where chat models use their chat format and base models the plain one. (That was the original
    analysis; the main one was changed after seeing the results of both.) Tables mark the two in
    an `analysis` or `formats` column. Only blank-filling on the main items was run in both
    formats: control pictures, noun-free conditions, arrow check and production are own format.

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
    picture_effect.csv has the picture's effect averaged over the VLMs, in both sets of formats.

Control pictures (results/cloze_control/, same format): 43 pictures English speakers describe
    consistently with IN (16) or ON (27) (Zhang 2013). control_summary.csv has the AUC of
    p_IN_closed for IN vs. ON pictures; control_paired.csv the change in error with the right
    picture. Read the BowPed-only rows: over all pictures, class is confounded with source.

Arrow check (results/arrow_check/): does each VLM know which object the arrow points to?
    arrow_summary.csv has the forced choice between the two objects (with the picture and with a
    blank one) and which one free answers name first; check arrow_answers.csv by hand. The
    picture may also favour an object for being prominent, not only for the arrow.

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
VLMs agree more with each other given the right picture than in each other condition. These use
the plain format; the *_own_format.csv files are the same with the models' own formats. Each
model counts once in either. Production answers are the same in both.

Printed numbers (numbers_effect.csv): the results with the picture numbers on Zhang's drawings
masked vs. the earlier ones with the numbers showing, if results/with_numbers/ exists.

Chat format (format_effect.csv): the same weights with and without the chat format (models
ending in -plain). Differences in Spearman with people, and whether the picture's gain differs
between the formats.

Writes <out-dir>/{cloze_items,cloze_summary,cloze_paired,picture_effect,format_effect,control_items,
control_summary,control_paired,arrow_items,arrow_answers,arrow_summary,production_items,
production_answers,production_summary,human_ceiling,agreement_matrix,agreement_pairs,
agreement_convergence,agreement_*_own_format,numbers_effect}.csv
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


def boot_spearman(x, h, draws):
    """Spearman(x, h) on each resample; draws is a list of index arrays of one length."""
    i = np.stack(draws, axis=1)
    a, b = [pd.DataFrame(v[i]).rank().to_numpy() for v in (np.asarray(x), np.asarray(h))]
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):  # no variation in a resample: nan
        return (a * b).sum(axis=0) / np.sqrt((a ** 2).sum(axis=0) * (b ** 2).sum(axis=0))


def summarize(df, pred_col, human_col, keys, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for key, g in df.groupby(keys):
        g = g.dropna(subset=[pred_col, human_col])
        x, y = g[pred_col].to_numpy(), g[human_col].to_numpy()
        boots = boot_spearman(x, y, [rng.integers(0, len(x), len(x)) for _ in range(n_boot)])
        boots = boots[~np.isnan(boots)]
        rows.append(dict(zip(keys, key if isinstance(key, tuple) else (key,)),
                         n_items=len(g),
                         spearman=spearman(x, y),
                         spearman_lo=np.percentile(boots, 2.5) if len(boots) else np.nan,
                         spearman_hi=np.percentile(boots, 97.5) if len(boots) else np.nan,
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
    draws = [rng.integers(0, len(h), len(h)) for _ in range(n_boot)]
    boots = boot_spearman(a, h, draws) - boot_spearman(b, h, draws)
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
    # in plain format, both Llama 3.2 Vision models share the text-only partner llama31-8b-it-plain
    df.loc[df.model == "llama32v-11b-it-plain", "family"] = "llama"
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


def in_formats(df, formats):
    """The rows of one set of models, each model in one format (see the top of this file)."""
    if formats == "plain":
        return df[df.fmt == "plain"]
    # llama31-8b-it-plain is a rerun of a chat model too, but also llama32v-11b's text-only partner
    rerun = df.model.str.endswith("-plain") & (df.model != "llama31-8b-it-plain")
    return df[~rerun]


def picture_effect(per_item, n_boot=5000, seed=0):
    """The picture's effect on agreement with people, averaged over the VLMs.

    Mean Spearman given the right picture minus that in each other condition, with a paired
    bootstrap CI over items; the models are fixed, so the CI does not cover other VLMs.
    """
    others = ["text", "mismatched_image", "blank_image"]
    rows = []
    for formats, label in [("plain", "main"), ("own", "robustness")]:
        w = in_formats(per_item, formats).pivot_table(index="item_id", columns=["model", "condition"],
                                                      values="p_IN_closed")
        vlms = sorted({m for m, c in w.columns if c == "image"})
        if not vlms:
            continue
        w = w[w[[(m, "image") for m in vlms]].notna().any(axis=1)]
        h = per_item.drop_duplicates("item_id").set_index("item_id").in_ratio[w.index].to_numpy()
        rng = np.random.default_rng(seed)
        draws = [np.arange(len(h))] + [rng.integers(0, len(h), len(h)) for _ in range(n_boot)]
        for other in others:
            use = [m for m in vlms if (m, other) in w and w[[(m, "image"), (m, other)]].notna().all(axis=None)]
            if not use:
                continue
            # models x resamples; the first column is the real items
            a, b = [np.array([boot_spearman(w[(m, c)], h, draws) for m in use]) for c in ("image", other)]
            d = a - b
            lo, hi = np.nanpercentile(d.mean(axis=0)[1:], [2.5, 97.5])
            rows.append(dict(analysis=label, formats=formats, comparison=f"image - {other}", n_models=len(use),
                             n_items=len(h), image=a[:, 0].mean(), other=b[:, 0].mean(), diff=d[:, 0].mean(),
                             lo=lo, hi=hi, excludes_0=lo > 0 or hi < 0, models_up=(d[:, 0] > 0).sum()))
    return pd.DataFrame(rows)


def format_effect(per_item, n_boot=5000, seed=0):
    """Chat vs. plain format for the same weights, on the pictured items.

    Per model and, over all models with the needed conditions, as the mean: Spearman with people
    in each format, the difference, and the difference between formats in the picture's gain
    (image - text, image - mismatched_image). Paired bootstrap CIs over items; models are fixed.
    """
    w = per_item.pivot_table(index="item_id", columns=["model", "condition"], values="p_IN_closed")
    if not any(c == "image" for _, c in w.columns):
        return pd.DataFrame()
    pictured = w.xs("image", axis=1, level="condition").notna().any(axis=1)
    w = w[pictured]
    h = per_item.drop_duplicates("item_id").set_index("item_id").in_ratio[w.index].to_numpy()
    chat_of = {m: m.removesuffix("-plain") for m in w.columns.levels[0] if m.endswith("-plain")}
    if "llama31-8b-it-plain" in chat_of:
        chat_of["llama31-8b-it-plain"] = "llama31-8b-it-nosys"  # the chat version without system header
    rng = np.random.default_rng(seed)
    # the same resampled items for every model
    draws = [np.arange(len(h))] + [rng.integers(0, len(h), len(h)) for _ in range(n_boot)]

    rho = {}  # (model, condition) -> Spearman with people on the real items, then on each resample
    for plain, chat in chat_of.items():
        for m in (plain, chat):
            for c in ["text", "image", "mismatched_image", "blank_image"]:
                if (m, c) in w and w[(m, c)].notna().all():
                    rho[m, c] = boot_spearman(w[(m, c)], h, draws)

    def row(name, measure, pairs, value):
        a = np.mean([value(chat) for _, chat in pairs], axis=0)
        b = np.mean([value(plain) for plain, _ in pairs], axis=0)
        d = b - a
        lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
        return dict(model=name, measure=measure, n_models=len(pairs), n_items=len(h), chat=a[0], plain=b[0],
                    plain_minus_chat=d[0], lo=lo, hi=hi, excludes_0=lo > 0 or hi < 0)

    rows = []
    for measure, needs, value in [
            ("text", ["text"], lambda m: rho[m, "text"]),
            ("image", ["image"], lambda m: rho[m, "image"]),
            ("picture gain: image - text", ["image", "text"], lambda m: rho[m, "image"] - rho[m, "text"]),
            ("picture gain: image - mismatched_image", ["image", "mismatched_image"],
             lambda m: rho[m, "image"] - rho[m, "mismatched_image"])]:
        pairs = [(p, c) for p, c in chat_of.items() if all((m, n) in rho for m in (p, c) for n in needs)]
        rows += [row(chat, measure, [(plain, chat)], value) for plain, chat in pairs]
        if len(pairs) > 1:
            rows.append(row("(mean)", measure, pairs, value))
    return pd.DataFrame(rows)


def mark_analysis(df, fmt):
    """Adds the column `analysis` (plain format = main) and puts the main rows first."""
    df = df.copy()
    df.insert(0, "analysis", np.where(fmt == "plain", "main", "robustness"))
    return df.sort_values("analysis", kind="stable", ignore_index=True)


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
    summary = mark_analysis(summary, summary.fmt)
    summary.to_csv(out_dir / "cloze_summary.csv", index=False)
    print("\nCloze: P(IN) / (P(IN) + P(on)) vs human in_ratio, IN = in + inside (main measure)")
    print(summary[summary.measure == "p_IN_closed"].drop(columns="measure").round(3).to_string(index=False))
    print("(cloze_summary.csv also has the bare in-vs-on measure, p_in_closed)")

    paired = paired_comparisons(per_item)
    fmt_of = per_item.drop_duplicates("model").set_index("model").fmt
    paired = mark_analysis(paired, paired.a.str.split(":").str[0].map(fmt_of))
    paired.to_csv(out_dir / "cloze_paired.csv", index=False)
    print("\nCloze, paired differences in Spearman (a - b, same items, 95% bootstrap CI)")
    print(paired.round(3).to_string(index=False))

    effect = picture_effect(per_item)
    if len(effect):
        effect.to_csv(out_dir / "picture_effect.csv", index=False)
        print("\nThe picture's effect, mean over the VLMs: Spearman with the human in_ratio")
        print(effect.round(3).to_string(index=False))

    fmt = format_effect(per_item)
    if len(fmt):
        fmt.to_csv(out_dir / "format_effect.csv", index=False)
        print("\nChat vs. plain format, same weights: Spearman with the human in_ratio")
        print(fmt.round(3).to_string(index=False))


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
    a, b = p[is_in][:, None], p[~is_in]
    return ((a > b) + 0.5 * (a == b)).mean()


def analyze_control(control, cloze_dir, out_dir, n_boot=2000, seed=0):
    """Positive control: do models separate the clear IN pictures from the clear ON ones?"""
    lp, keys = load_cloze(cloze_dir)
    if lp is None:
        print("\nNo control-picture results found")
        return
    per_item = (lp.groupby(keys[:-1])[["p_IN_closed", "p_in_closed", "p_other_open"]].mean().reset_index()
                .merge(control[["item_id", "frame", "human_class"]], on="item_id"))
    per_item.to_csv(out_dir / "control_items.csv", index=False)
    fmt_of = per_item.drop_duplicates("model").set_index("model").fmt

    rows, paired = [], []
    for subset, pics in [("BowPed", control[control.source == "BowPed1992"]), ("all", control)]:
        rng = np.random.default_rng(seed)
        is_in = pics.set_index("item_id").human_class.eq("IN")
        y = is_in.to_numpy()
        ids_in, ids_on = np.flatnonzero(y), np.flatnonzero(~y)
        # the same resampled pictures (stratified by class) for every model and condition
        draws = [np.concatenate([rng.choice(ids_in, len(ids_in)), rng.choice(ids_on, len(ids_on))])
                 for _ in range(n_boot)]
        wide = {cond: g.pivot_table(index="item_id", columns="model", values="p_IN_closed").reindex(is_in.index)
                for cond, g in per_item.groupby("condition")}
        vlms = list(wide["image"].columns) if "image" in wide else []
        for cond, w in wide.items():
            scores = {m: w[m].to_numpy() for m in w}
            if len(vlms) > 1 and set(vlms) <= set(w.columns):
                scores["(VLMs, mean rank)"] = w[vlms].rank().mean(axis=1).to_numpy()
            for model, p in scores.items():
                if np.isnan(p).any():
                    print(f"Skipping {model} {cond}: not all control pictures were scored")
                    continue
                lo, hi = np.percentile([auc(p[i], y[i]) for i in draws], [2.5, 97.5])
                row = dict(pictures=subset, model=model, condition=cond, n_in=y.sum(), n_on=(~y).sum(),
                           auc=auc(p, y), lo=lo, hi=hi)
                if model in w:
                    row.update(acc_in=(p[y] > .5).mean(), acc_on=(p[~y] < .5).mean(),
                               error=np.abs(p - y).mean())
                rows.append(row)
        # With the nouns given, AUC is near its ceiling from the text alone, so compare the
        # distance of p_IN_closed from the correct class instead (negative = picture helps).
        for other in ["text", "mismatched_image", "blank_image"]:
            if other not in wide or not vlms:
                continue
            d = (wide["image"][vlms].sub(y.astype(float), axis=0).abs()
                 - wide[other][vlms].sub(y.astype(float), axis=0).abs())
            means = [("(VLMs, mean)", d.mean(axis=1))]
            if 1 < len(plain := [m for m in vlms if fmt_of[m] == "plain"]) < len(vlms):
                means.append(("(plain-format VLMs, mean)", d[plain].mean(axis=1)))
            for model, x in [*d.items(), *means]:
                x = x.to_numpy()
                lo, hi = np.percentile([x[i].mean() for i in draws], [2.5, 97.5])
                paired.append(dict(pictures=subset, model=model, comparison=f"image - {other}",
                                   error_diff=x.mean(), lo=lo, hi=hi, excludes_0=lo > 0 or hi < 0))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "control_summary.csv", index=False)
    print("\nControl pictures: separating clear IN from clear ON (AUC of p_IN_closed, 0.5 = chance)")
    print("BowPed pictures only: 26 of the 27 ON pictures but half of the IN pictures are BowPed, so")
    print("over all pictures drawing style gives the class away (control_summary.csv has both).")
    print("(acc_in / acc_on = share on the right side of 0.5; error = mean distance from the class)")
    print(summary[summary.pictures == "BowPed"].drop(columns="pictures").round(3).to_string(index=False))
    if paired:
        paired = pd.DataFrame(paired)
        paired.to_csv(out_dir / "control_paired.csv", index=False)
        print("\nControl pictures, with nouns: change in error with the right picture (negative = helps)")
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


# Other names for the objects, for coding free answers in the arrow check.
FIGURE_SYNONYMS = {
    "bow": ["ribbon", "knot"], "telephone": ["phone"], "fruit": ["apple", "orange"], "bugs": ["insect", "spider", "ant"],
    "cork": ["stopper"], "lamp": ["light", "bulb", "lightbulb"], "person": ["man", "boy", "woman", "figure"],
    "man": ["person", "boy", "figure"], "nail": ["screw", "pin"], "bird nest": ["nest"], "knot": ["loop"],
    "driver and passengers": ["driver", "passenger", "people", "person", "man", "men"],
    "driver and passenger": ["driver", "people", "person", "man", "men"],
    "pilot and passengers": ["pilot", "passenger", "people", "person", "man", "men"],
    "children": ["child", "kid", "people"], "girls": ["women", "woman", "people"], "box": ["package"],
    "rabbit": ["bunny", "hare"], "house": ["cabin", "hut", "building", "cottage"], "planets": ["planet"],
    "oasis": ["pond", "water", "pool"], "bookmark": ["ribbon"], "cup": ["teacup", "mug"], "spider": ["fly", "bug", "insect"],
    "coat": ["jacket"], "papers": ["paper", "sheet"], "hose": ["rope", "snake"], "bandage": ["band-aid", "band"],
    "clothes": ["clothing", "shirt", "laundry", "pants"], "leaves": ["leaf"], "picture": ["painting", "frame"],
    "raindrops": ["rain", "drop", "raindrop"], "writing": ["ucla", "text", "word", "logo", "letters"],
    "pendant": ["charm"], "strap": ["handle"], "wheat": ["crop"], "truck": ["lorry"], "gate": ["door"],
    "page": ["paper"], "point c": ["point", "letter c"], "freckles": ["freckle"],
    # other objects whose last word is not how people would name them
    "angle r": ["angle"], "tree stump": ["tree", "trunk"], "cupboard door": ["cupboard", "cabinet"],
    "solar system": ["orbit", "sun"], "man's head": ["man", "person"], "doghouse": ["dog house", "kennel"],
    "clothesline": ["line", "rope"], "woods": ["forest", "trees"],
}


def name_pattern(noun):
    full = re.sub(r"^(the|a|an|his|her)\s+", "", noun.lower())
    head = full.split()[-1]
    nouns = {full, head} | set(FIGURE_SYNONYMS.get(full, [])) | set(GROUND_SYNONYMS.get(head, []))
    alt = "|".join(re.escape(n) for n in sorted(nouns, key=len, reverse=True))
    return re.compile(rf"\b(?:{alt})(?:e?s)?\b")


# Wording that mentions the arrow or the picture itself, not an object in it.
_ARROW_ECHO = re.compile(r"\bpoints?\s+(?:directly\s+|specifically\s+)?(?:to|at|toward|towards)\b"
                         r"|\b(?:in|of|on)\s+(?:the|this)\s+(?:picture|image|drawing)\b"
                         r"|\b(?:the|this)\s+(?:picture|image|drawing)\s+(?:shows|depicts|is of|provided)\b")


def first_named(answer, figure_pattern, ground_pattern_):
    """Which of the two objects an answer names first: figure, ground or neither."""
    text = _ARROW_ECHO.sub(" ~ ", answer.lower().replace("*", "").replace("\n", " "))
    found = [(m.start(), k) for m, k in [(figure_pattern.search(text), "figure"),
                                         (ground_pattern_.search(text), "ground")] if m]
    return min(found)[1] if found else "neither"


def analyze_arrow(arrow_dir, out_dir, n_boot=2000, seed=0):
    """Does each VLM know which of the two objects the arrow points to?"""
    files = sorted(f for f in arrow_dir.glob("*.csv") if not f.name.endswith(".partial.csv"))
    if not files:
        print("\nNo arrow-check results found")
        return
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    w = df.pivot_table(index=["model", "item_set", "item_id"], columns=["condition", "choice"], values="logprob")
    out = pd.DataFrame({c: w[c]["figure"] - w[c]["ground"] for c in ["image", "blank_image"]}).reset_index()
    out["shift"] = out.image - out.blank_image  # > 0: the picture moves the model to the arrowed object

    coded = []
    for f in sorted(p for p in arrow_dir.glob("*.answers.jsonl") if ".partial." not in p.name):
        for line in f.open(encoding="utf-8"):
            r = json.loads(line)
            pf, pg = name_pattern(r["figure"]), name_pattern(r["ground"])
            for a in r["answers"]:
                coded.append(dict(model=r["model"], item_set=r["item_set"], item_id=r["item_id"],
                                  figure=r["figure"], ground=r["ground"], answer=a, named=first_named(a, pf, pg)))
    ans = pd.DataFrame(coded)
    ans.to_csv(out_dir / "arrow_answers.csv", index=False)
    shares = (pd.crosstab([ans.model, ans.item_id], ans.named, normalize="index")
              .reindex(columns=["figure", "ground", "neither"], fill_value=0).add_prefix("free_").reset_index())
    out = out.merge(shares, on=["model", "item_id"], how="left")
    out.to_csv(out_dir / "arrow_items.csv", index=False)

    rng = np.random.default_rng(seed)
    rows = []
    for model, g in out.groupby("model"):
        hit = (g["shift"] > 0).to_numpy()
        lo, hi = np.percentile([hit[rng.integers(0, len(hit), len(hit))].mean() for _ in range(n_boot)], [2.5, 97.5])
        rows.append(dict(model=model, n_items=len(g), picks_figure=(g.image > 0).mean(),
                         picks_figure_blank=(g.blank_image > 0).mean(), shift_to_figure=hit.mean(), lo=lo, hi=hi,
                         free_figure=g.free_figure.mean(), free_ground=g.free_ground.mean(),
                         free_neither=g.free_neither.mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "arrow_summary.csv", index=False)
    print("\nArrow check: does the model know which object the arrow points to?")
    print("picks_figure: share of items where the arrowed object beats the other one (with picture / blank);")
    print("shift_to_figure: share where the picture moves the model towards the arrowed object (0.5 = chance);")
    print("free_*: which of the two a free answer names first")
    print(summary.round(3).to_string(index=False))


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


def numbers_effect(items, results, out_dir):
    """Did the picture numbers printed on Zhang's drawings matter? Compares the results with the
    numbers masked (results/cloze) to the earlier ones (results/with_numbers/cloze)."""
    old, keys = load_cloze(results / "with_numbers" / "cloze")
    new, _ = load_cloze(results / "cloze")
    if old is None or new is None:
        return
    h = items.set_index("item_id").in_ratio
    rows = []
    for cond in ["image", "mismatched_image", "nounfree_image"]:
        a, b = [x[x.condition == cond].pivot_table(index="item_id", columns="model", values="p_IN_closed")
                for x in (new, old)]
        for model in a.columns.intersection(b.columns):
            d = pd.concat([a[model], b[model], h], axis=1, join="inner").dropna().to_numpy()
            diff, lo, hi = paired_diff(d[:, 0], d[:, 1], d[:, 2])
            rows.append(dict(model=model, condition=cond, n_items=len(d), masked=spearman(d[:, 0], d[:, 2]),
                             with_numbers=spearman(d[:, 1], d[:, 2]), diff=diff, lo=lo, hi=hi,
                             mean_abs_change_in_p=np.abs(d[:, 0] - d[:, 1]).mean()))
    if rows:
        out = pd.DataFrame(rows)
        out.to_csv(out_dir / "numbers_effect.csv", index=False)
        print("\nPrinted picture numbers masked vs. shown: Spearman with the human in_ratio")
        print(out.round(3).to_string(index=False))


def model_agreement(items, out_dir, formats="plain"):
    """How far models agree with each other, item by item, on the pictured items.

    formats: "plain" for the main analysis, "own" for the robustness check.

    Each column is one model in one condition (p_IN_closed), or one VLM's free production
    (model_in_ratio), plus the human in_ratio. Spearman over the items both columns have.
    """
    suffix = "" if formats == "plain" else "_own_format"
    pictured = set(items.loc[items.image_path.notna(), "item_id"])
    cols = {}
    f = out_dir / "cloze_items.csv"
    if f.exists():
        c = pd.read_csv(f)
        c = c[c.condition != "nounfree_blank"]  # same text, nothing to see: no item differences
        c = in_formats(c, formats)
        for (model, cond), g in c.groupby(["model", "condition"]):
            cols[f"{model}:{cond}"] = g.set_index("item_id").p_IN_closed
    f = out_dir / "production_items.csv"
    if f.exists():
        p = pd.read_csv(f)
        for model, g in p.groupby("model"):
            if f"{model}-plain:image" in cols:  # the same weights; production itself is in chat format
                model += "-plain"
            cols[f"{model}:production"] = g.set_index("item_id").model_in_ratio
    if not cols:
        return
    cols["human"] = items.set_index("item_id").in_ratio
    w = pd.DataFrame(cols)
    w = w[w.index.isin(pictured)]
    w.corr(method=lambda a, b: spearman(a, b)).to_csv(out_dir / f"agreement_matrix{suffix}.csv")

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
    pairs.to_csv(out_dir / f"agreement_pairs{suffix}.csv", index=False)

    print("\n" + ("MAIN ANALYSIS, plain format:" if formats == "plain" else
                  "ROBUSTNESS CHECK, chat models in their own format:"))
    print(f"Agreement between models (Spearman on the pictured items; agreement_pairs{suffix}.csv)")
    same = pairs[pairs.kind.str.startswith("same model")].copy()
    same["model"] = same.a.str.split(":").str[0]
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
        conv.to_csv(out_dir / f"agreement_convergence{suffix}.csv", index=False)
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
    analyze_arrow(results / "arrow_check", out_dir)
    analyze_production(items, results / "production", out_dir)
    model_agreement(items, out_dir)
    model_agreement(items, out_dir, formats="own")
    numbers_effect(items, results, out_dir)


if __name__ == "__main__":
    main()
