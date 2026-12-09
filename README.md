# In vs. on in LLMs and VLMs

Do language models and vision-language models choose *in* and *on* the way people do?
Human data: English production responses to the Bowerman & Pederson (1992) topological
relations pictures and Zhang's (2013) supplemental pictures, restricted to the 46 pictures
where both *in* and *on* were produced (`in-on overlap.xlsx`).

## Data

| File | What it is |
|---|---|
| `data/items.csv` | The item table: picture, figure, ground, blank frame, human counts. Built by `scripts/build_items.py`; do not edit by hand |
| `data/item_annotations.csv` | Hand annotations (picture match, figure/ground nouns, notes) joined to the xlsx |
| `data/stimuli/zhang2013/` | Zhang's 51 pictures extracted from her appendix (Z072–Z137) |
| `data/1992_Topological_relations_picture_series/` | BowPed pictures M01–M71 (CC BY-NC-SA 4.0) |
| `data/descriptions.csv` | *To write:* preposition-free descriptions, columns `item_id, desc_id, description` |

Human columns are the share of participants (n = 28; 27 for the cow item) who used each
preposition at least once. People could give more than one answer, so `on_share + in_share`
can exceed 1. Models are compared on `in_ratio = in / (in + on)`. The captions in the xlsx are
Zhang's labels for the pictures, not responses; only their nouns are used. Four items
(i25, i32, i35, i36) have no picture and are run text-only.

## Tests

1. **Fill in the blank.** "The [figure] is ___ the [ground]." Every candidate preposition is
   put in the blank and the whole sentence is scored; `p_in_closed = P(in) / (P(in) + P(on))`.
   Conditions: `text` (nouns only), `description` (preposition-free description first),
   `image`, and two image controls, `blank_image` and `mismatched_image`.
   Text-only LLMs get the text conditions; VLMs get all of them, with identical text.
2. **Free production** (VLMs with the picture only). Sample answers to "Where is the X?" at
   temperature 1 and count how many use *in* / *on*.

Chat models answer "Where is the X?" with the sentence as their reply; base models score the
sentence directly. Models in a pair share the same format. See `prepalt/models.py` for the
registry and pairs.

## Running

```bash
pip install -r requirements.txt
huggingface-cli login          # Llama, Gemma and PaliGemma are gated: accept their licenses first

python scripts/run_cloze.py --model qwen25vl-7b --dry-run   # print prompts only
python scripts/run_cloze.py --model qwen25vl-7b
python scripts/run_cloze.py --model qwen25-7b-it
python scripts/run_production.py --model qwen25vl-7b --n-samples 50
python scripts/analyze.py
```

Results go to `results/cloze/<model>.csv` (with the exact prompts in `.prompts.jsonl`),
`results/production/<model>.jsonl`, and `results/analysis/`.

Up to ~12B fits on a single L4 (24 GB) in bf16; the 32B models need an A100/H100 (80 GB).

## Open points

- `pali-nolora` has no model card or tokenizer; the PaliGemma tokenizer and a
  `caption en` prompt are assumed. Confirm the input format with the author.
- Zhang's pictures highlight the figure in yellow and contain their printed number; the
  BowPed pictures are black-and-white with an arrow only. Consider cropping the numbers and
  keep picture source as a factor in the analysis.
- Production coding uses the first sentence of each answer; check
  `results/analysis/production_answers.csv` by hand.
