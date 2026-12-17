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
   pictures (AUC, 0.5 = chance). Report the BowPed-only figures (8 IN, 26 ON): 26 of the 27
   ON pictures but only half of the IN pictures are BowPed, so over all 43 drawing style alone
   gives the class away. Some object names are ours (`names_from` in the csv).
   **Arrow check** (`run_arrow_check.py`, VLMs): whether a model knows which object the arrow
   points to, so that failing the noun-free test can be told apart from missing the arrow. Scores
   "The arrow points to the [figure]" vs. "the [ground]", and samples answers to "What object is
   the arrow pointing to?".
2. **Free production** (VLMs with the picture only). Sample answers to "Where is the X in
   relation to the Y?" at temperature 1 (both objects named, as people had both names under
   each picture) and count how many use IN (*in*, *inside*, *within*) or ON (*on*).

### Plain and chat format

**The main blank-filling analysis uses the plain format:** the sentence follows the picture
directly, with no chat turns, system prompt or question, so every model gets the same kind of
input. Base models are always run this way; chat models have an extra version for it, ending in
`-plain`.

**Robustness check: each model's own format.** Chat models answer "Where is the X?" with the
sentence as their reply; base models stay in plain format. This was the original analysis. We made
plain format the main one after seeing the results of both, so report both.

| Tables in `results/analysis/` | Main (plain) | Robustness (own format) |
|---|---|---|
| `cloze_summary.csv`, `cloze_paired.csv` | `analysis` = main | `analysis` = robustness (the chat runs; base models are the same in both) |
| `picture_effect.csv` (mean over the VLMs) | `formats` = plain | `formats` = own |
| `agreement_{matrix,pairs,convergence}` | `.csv` | `_own_format.csv` |

`format_effect.csv` compares the two formats for the same weights.

Only blank-filling on the main items was run in both formats. The control pictures, the noun-free
conditions, the arrow check and free production use each model's own format, which is chat for
the chat models; say so when reporting them. In `control_paired.csv`, "(plain-format VLMs, mean)"
covers the base VLMs alone.

Models in a pair share the same format. Each `-plain` version runs on the same server as its chat
version, because scores differ slightly between GPU types. See `prepalt/models.py` for the
registry and pairs.

## Running

```bash
pip install -r requirements.txt
huggingface-cli login          # Llama, Gemma and PaliGemma are gated: accept their licenses first

python scripts/build_items.py                              # after any change to item_annotations.csv
python scripts/build_control_items.py                      # the 43 control pictures
python scripts/smoke_test.py                               # checks scores against each model's own loss
python scripts/run_cloze.py --model qwen25vl-7b --dry-run   # print prompts only
python scripts/run_cloze.py --model qwen25vl-7b-plain       # main analysis
python scripts/run_cloze.py --model qwen25vl-7b             # chat format, for the robustness check
python scripts/run_cloze.py --model qwen25vl-7b --item-set control
python scripts/run_cloze.py --model qwen25-7b-it
python scripts/run_production.py --model qwen25vl-7b --n-samples 50
python scripts/run_arrow_check.py --model qwen25vl-7b
python scripts/analyze.py

# every model in a group; runs only missing conditions (Slurm settings are in these files)
sbatch scripts/submit_l4.sh        # up to 8B, 24 GB L4
sbatch scripts/submit_a100.sh      # 11B-32B, 94 GB slice
```

Results go to `results/cloze/<model>/<condition>.csv` (with the exact prompts in
`<condition>.prompts.jsonl`), `results/cloze_control/` for the control pictures, `results/arrow_check/`, `results/production/<model>.jsonl`, and `results/analysis/`.
Conditions are stored separately, so one can be rerun with `--conditions` without touching
the rest. Runs with `--items` write
`*.partial.*` files, which the analysis ignores.

Models up to ~8B fit a single L4 (24 GB) in bf16. Llama 3.2 Vision 11B and Gemma 3 12B need
~22-24 GB for weights alone, and the 32B models ~65 GB (an 80 GB card), so those go on an
A100/H100. A model that doesn't fit stops with a message instead of spilling onto the CPU.

Both Llama 3.2 Vision models carry the text weights of Llama 3.1 8B *Instruct*, the base one
included (checked on samples of public copies of the weights), so their `text` results should
be close to the partner's; that is a check on the setup, and the comparison of interest is the
same model with and without the picture. The partners are `llama31-8b-it-nosys` (Instruct without
its default system header) for `llama32v-11b-it`, and `llama31-8b-it-plain` (Instruct with no
chat format) for `llama32v-11b` and `llama32v-11b-it-plain`. `llama31-8b` is a different model from `llama32v-11b`'s text side.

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
- Zhang's pictures highlight the figure in yellow; the BowPed pictures are black-and-white with
  an arrow only. Keep picture source as a factor in the analysis.
- Zhang's pictures have their picture number printed on them, and in the arrow check up to 20%
  of a model's answers on them named the number. `load_image` now paints the numbers white
  (`PRINTED_NUMBERS` in `prepalt/data.py`; the files are unchanged). The results from before are
  in `results/with_numbers/` (made by `scripts/archive_numbered.sh`), and `numbers_effect.csv`
  compares the two.
- Picture 132 (i45, knot in rope) has no arrow, so the noun-free wording doesn't fit it.
- Production answers are coded by the preposition before the ground noun (or a listed
  synonym, e.g. mug for cup); answers locating the figure relative to something else
  ("on a branch") are uncodable. With the earlier figure-only prompt, 26-79% of answers
  were codable, depending on the model; `codable` in production_summary.csv gives the share.
  `results/analysis/production_answers.csv` shows the matched phrase for each answer.
  Gemma 3 4B pt mostly rambled with the earlier figure-only prompt; check its answers.
