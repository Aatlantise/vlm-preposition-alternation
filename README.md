# In vs. on in LLMs and VLMs

Do VLMs and LLMs refer to the same spatial relations when they use prepositions?
Do they use the same prepositions as humans do to convey the same spatial relations?
Human data: English production responses to the Bowerman & Pederson (1992) topological
relations pictures and Zhang's (2013) supplemental pictures, restricted to the 46 pictures
where both *in* and *on* were produced (`in-on overlap.xlsx`). Cite both Bouabida (2026) and
Zhang (2013) for these data (28 English speakers; Zhang's own Study 1 had 25).

In Zhang's procedure (2013, sec. 2.2.2-2.2.3), participants were asked in writing to describe
where the yellow object the arrow points to is "in relation to the other black-and-white part
of the picture", with both object names printed under each picture. We assume the
spreadsheet's participants were tested the same way. Zhang counted *in*, *inside* and *within*
as IN, and only *on* as ON.

- Bouabida, N. (2026). *Cognitive perspectives on space: Tracing cross-linguistic variation in
  Moroccan Arabic and English prepositions.* Dissertation, Moulay Ismail University.
- Zhang, Y. (2013). *Spatial representation of topological concepts IN and ON: A comparative
  study of English and Mandarin Chinese.* Dissertation, Concordia University.
- Bowerman, M., & Pederson, E. (1992). Topological relations picture series. In S. C. Levinson
  (Ed.), *Space stimuli kit 1.2* (p. 51). Max Planck Institute for Psycholinguistics.
  doi:10.17617/2.883589

## Data

| File | What it is |
|---|---|
| `data/items.csv` | The item table: picture, figure, ground, blank frame, human counts. Built by `scripts/build_items.py`; do not edit by hand |
| `data/item_annotations.csv` | Hand annotations (picture match, figure/ground nouns, notes) joined to the xlsx |
| `data/control_items.csv` | 43 clear-cut pictures (16 IN, 27 ON) from Zhang's Figures 2-2 and 2-3 that are not in `items.csv`. Built by `scripts/build_control_items.py`, which holds the object names |
| `data/stimuli/zhang2013/` | Zhang's 51 pictures extracted from her appendix (Z072–Z137) |
| `data/1992_Topological_relations_picture_series/` | BowPed pictures M01–M71 (CC BY-NC-SA 4.0) |

Human columns are the share of participants (n = 28; 27 for the cow item) who used each
preposition at least once. People could give more than one answer, so `on_share + in_share`
can exceed 1. Models are compared on `in_ratio = in / (in + on)`. The captions in the xlsx are
Zhang's labels for the pictures, not responses; only their nouns are used. Four items
(i25, i32, i35, i36) have no picture and are run text-only.

## Tests

1. **Fill in the blank.** "The [figure] is ___ the [ground]." Every candidate preposition is
   put in the blank and the whole sentence is scored. Main measure, following Zhang's IN class:
   `p_IN_closed = (P(in) + P(inside)) / (P(in) + P(inside) + P(on))`; the bare
   `p_in_closed = P(in) / (P(in) + P(on))` is reported alongside.
   Conditions: `text` (nouns only), `image`, and two image controls, `blank_image` and
   `mismatched_image`. Text-only LLMs get `text`; VLMs get all four, with identical text.
   Two more VLM conditions remove the nouns: `nounfree_image` scores "The object the arrow points
   to is ___ the other object." for every item, so only the picture can tell items apart, and
   `nounfree_blank` is its blank-picture baseline.
   (A `description` condition, with a preposition-free scene description before the blank,
   is implemented but not used in this study; it runs only if `data/descriptions.csv` exists,
   with columns `item_id, desc_id, description`.)
   **Control pictures** (`--item-set control`): the same conditions on 43 pictures that at least
   90% of Zhang's English speakers described with IN or ON, with a clear majority for one. Only
   that majority class is published, so models are scored on how well they separate IN from ON
   pictures (AUC, 0.5 = chance). Some object names are ours (`names_from` in the csv).
2. **Free production** (VLMs with the picture only). Sample answers to "Where is the X in
   relation to the Y?" at temperature 1 (both objects named, as people had both names under
   each picture) and count how many use IN (*in*, *inside*, *within*) or ON (*on*).

In the blank-filling test, chat models answer "Where is the X?" with the sentence as their reply; base models score the
sentence directly. Models in a pair share the same format. See `prepalt/models.py` for the
registry and pairs.

## Running

```bash
pip install -r requirements.txt
huggingface-cli login          # Llama, Gemma and PaliGemma are gated: accept their licenses first

python scripts/build_items.py                              # after any change to item_annotations.csv
python scripts/build_control_items.py                      # the 43 control pictures
python scripts/smoke_test.py                               # checks scores against each model's own loss
python scripts/run_cloze.py --model qwen25vl-7b --dry-run   # print prompts only
python scripts/run_cloze.py --model qwen25vl-7b
python scripts/run_cloze.py --model qwen25vl-7b --item-set control
python scripts/run_cloze.py --model qwen25-7b-it
python scripts/run_production.py --model qwen25vl-7b --n-samples 50
python scripts/analyze.py

bash scripts/run_all.sh l4      # every model that fits an L4; runs only missing conditions
bash scripts/run_all.sh a100    # 11B-32B models
```

Results go to `results/cloze/<model>/<condition>.csv` (with the exact prompts in
`<condition>.prompts.jsonl`), `results/cloze_control/` for the control pictures, `results/production/<model>.jsonl`, and `results/analysis/`.
Conditions are stored separately, so one can be rerun with `--conditions` without touching
the rest. Runs with `--items` write
`*.partial.*` files, which the analysis ignores.

Models up to ~8B fit a single L4 (24 GB) in bf16. Llama 3.2 Vision 11B and Gemma 3 12B need
~22-24 GB for weights alone, and the 32B models ~65 GB, so those go on an A100/H100.

The scripts stop if CUDA is unavailable rather than silently running on CPU. If torch warns
that the NVIDIA driver is too old, install a torch wheel built for a CUDA version your driver
supports (see `nvidia-smi`). `PREPALT_ALLOW_CPU=1` runs on CPU on purpose.

### The PaliGemma family

`gemma-2b`, `paligemma-3b` and `pali-nolora` score sentences in COCO caption style
("the bow is on the candle": lowercase, no full stop), the style the captioners were trained
on. `pali-nolora` is scored as `<bos>caption en\n` + caption, with only the caption scored,
per its developer. Before running it, check it against the developer's reference surprisals:

```bash
python scripts/check_pali_nolora.py --reference ../grounded-adp/en_groundedness.tsv
```

Expect "caption" near 0 after `<bos>`, "a" as first word near 0.408 nats, and caption sums
close to the reference. Validated on an L4: with `<bos>`, "a" = 0.405 and word surprisals
match the reference to ~0.03 nats except the caption's last word, where the reference adds a
trailing-whitespace correction (irrelevant here: candidates share their last word). Without
`<bos>` the match is worse and the prefix's newline costs 6.5 nats, so `<bos>` stays.

## Open points
- Zhang's pictures highlight the figure in yellow and contain their printed number; the
  BowPed pictures are black-and-white with an arrow only. Consider cropping the numbers and
  keep picture source as a factor in the analysis.
- Production answers are coded by the preposition before the ground noun (or a listed
  synonym, e.g. mug for cup); answers locating the figure relative to something else
  ("on a branch") are uncodable. With the earlier figure-only prompt, 26-79% of answers
  were codable, depending on the model; `codable` in production_summary.csv gives the share.
  `results/analysis/production_answers.csv` shows the matched phrase for each answer.
  Gemma 3 4B pt mostly rambled with the earlier figure-only prompt; check its answers.
