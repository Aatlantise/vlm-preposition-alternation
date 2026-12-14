"""Smoke test for prepalt scoring on CPU.

For each model: score two items in text and image conditions, and check the scorer's
sum log-prob against an independent computation (the model's own loss on labels that
mask everything but the sentence).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("PREPALT_ALLOW_CPU", "1")  # small enough for CPU; uses the GPU when there is one

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

from prepalt.data import CANDIDATES, condition_image, load_items, mismatch_map
from prepalt.models import ModelSpec, get_spec, load
from prepalt.scoring import Scorer

torch.manual_seed(0)
items = load_items()
by_id = {it.item_id: it for it in items}
mm = mismatch_map(items)
test_items = [by_id["i01"], by_id["i14"]]  # BowPed jpg, Zhang png


def check(scorer, item, image, context=None):
    prompt, scores = scorer.score(item, image, context, [item.sentence(c) for c in CANDIDATES])
    # independent: model loss with labels on the sentence only
    enc, text = scorer._encode_prompt(item, image, context)
    lead = " " if (text and not text[-1].isspace() and not text.endswith(">")) else ""
    tgt = scorer.tok(lead + item.sentence("in"), add_special_tokens=False).input_ids
    inputs = scorer._append_target(enc, tgt)
    labels = inputs["input_ids"].clone()
    labels[:, : labels.shape[1] - len(tgt)] = -100
    inputs["labels"] = labels
    with torch.no_grad():
        loss = scorer.model(**scorer._to_device(inputs)).loss.item()
    ref = -loss * len(tgt)
    got = scores[0][0]
    assert abs(ref - got) < 1e-3 * max(1, abs(ref)), (ref, got)
    return prompt, scores


def run(scorer, conditions):
    for it in test_items:
        for cond in conditions:
            img = condition_image(it, cond, by_id, mm)
            prompt, scores = check(scorer, it, img)
            ctx_prompt, _ = check(scorer, it, None, context="A description without prepositions.") \
                if cond == "text" else (None, None)
            lp = {c: round(s[0], 2) for c, s in zip(CANDIDATES[:3], scores)}
            print(f"  {it.item_id} {cond:16s} ok  {lp}")
    print("  prompt sample:", repr(prompt[-160:]))
    if ctx_prompt:
        print("  with description:", repr(ctx_prompt[-160:]))


def tiny_vlm(hf_id, family):
    """Randomly initialised small copy of a VLM, with its real processor."""
    cfg = AutoConfig.from_pretrained(hf_id)
    tc = cfg.text_config
    for k, v in dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, max_window_layers=2).items():
        if hasattr(tc, k):
            setattr(tc, k, v)
    if getattr(tc, "layer_types", None) is not None:
        # one entry per layer; the real models use full attention throughout
        tc.layer_types = ["full_attention"] * tc.num_hidden_layers
    if hasattr(tc, "head_dim"):
        tc.head_dim = 16
    if hasattr(tc, "rope_scaling") and tc.rope_scaling and "mrope_section" in tc.rope_scaling:
        tc.rope_scaling["mrope_section"] = [2, 3, 3]
    if hasattr(tc, "rope_parameters") and tc.rope_parameters and "mrope_section" in tc.rope_parameters:
        tc.rope_parameters["mrope_section"] = [2, 3, 3]
    vc = cfg.vision_config
    for k, v in dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64,
                     fullatt_block_indexes=[1], deepstack_visual_indexes=[1]).items():
        if hasattr(vc, k):
            setattr(vc, k, v)
    model = AutoModelForImageTextToText.from_config(cfg).eval()
    proc = AutoProcessor.from_pretrained(hf_id)
    spec = ModelSpec(f"tiny-{family}", hf_id, "vlm", "chat", family, "vlm")
    return Scorer(spec, model, proc)


which = sys.argv[1:] or ["smol", "tiny-qwen25vl", "tiny-qwen3vl"]

if "smol" in which:
    for key, conds in [("smollm2-135m-it", ["text"]),
                       ("smolvlm-256m-it", ["text", "image", "blank_image", "mismatched_image"])]:
        print(key)
        spec = get_spec(key)
        model, proc = load(spec)
        run(Scorer(spec, model, proc), conds)
        if spec.has_vision:
            sc = Scorer(spec, model, proc)
            img = condition_image(test_items[0], "image", by_id, mm)
            prompt, answers = sc.generate(test_items[0], img, n_samples=3, max_new_tokens=15, batch=3)
            print("  production:", answers)

if "tiny-qwen25vl" in which:
    print("tiny Qwen2.5-VL (random weights)")
    run(tiny_vlm("Qwen/Qwen2.5-VL-3B-Instruct", "qwen25"), ["text", "image"])

if "tiny-qwen3vl" in which:
    print("tiny Qwen3-VL (random weights)")
    run(tiny_vlm("Qwen/Qwen3-VL-2B-Instruct", "qwen3"), ["text", "image"])

print("ALL OK")
