"""Model registry and loading.

Each entry says how a model is prompted:

kind
    causal     text-only causal LM (AutoModelForCausalLM)
    vlm        image-text model (AutoModelForImageTextToText); also run without an image
    paligemma  PaliGemma: prefix-LM over image + prefix, scored on the suffix
fmt
    plain      no chat template; the sentence follows the (optional) image and context
    chat       user turn = [image] + question, assistant turn = the sentence
plain_text / plain_image
    Templates for fmt=plain with a {context} slot, tokenized without extra special
    tokens. If omitted for a causal model, the tokenizer's own BOS handling is used.

Members of a pair should share fmt (base with base, instruct with instruct), so the
only difference between them is the vision training.
"""

import os
from dataclasses import dataclass, field, replace

import torch


@dataclass
class ModelSpec:
    key: str
    hf_id: str
    kind: str
    fmt: str
    family: str
    role: str  # "llm", "vlm", or "lm-noimage" (a VLM's language model fine-tuned to work without images)
    system_prompt: str | None = None
    chat_kwargs: dict = field(default_factory=dict)
    plain_text: str | None = None
    plain_image: str | None = None
    tokenizer_id: str | None = None
    prefix: str = "caption en"  # PaliGemma task prefix
    production_template: str | None = None  # plain-format free production prompt, {image} and {question}
    trust_remote_code: bool = False
    # Score sentences in COCO caption style: lowercase, no final full stop
    # ("the bow is on the candle"). The PaliGemma captioners expect it: in the reference
    # surprisals, "a" opens a caption at 0.41 nats, "A" at 10.3.
    caption_style: bool = False
    note: str = ""

    @property
    def has_vision(self) -> bool:
        return self.kind in ("vlm", "paligemma")

    def styled(self, sentence: str) -> str:
        if not self.caption_style:
            return sentence
        return sentence.rstrip(".").lower()


QWEN_SYSTEM = "You are a helpful assistant."  # set explicitly so both Qwen2.5 members get the same system turn

# Llama 3.2 Vision's own template adds a system header with today's date to prompts without a
# picture and drops it for prompts with one. This one never adds it (the format the model was
# tuned on for pictures), so the text is the same in every condition and for its text-only partner.
LLAMA_CHAT = (
    "<|begin_of_text|>{% for m in messages %}<|start_header_id|>{{ m['role'] }}<|end_header_id|>\n\n"
    "{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for c in m['content'] %}"
    "{% if c['type'] == 'image' %}<|image|>{% else %}{{ c['text'] }}{% endif %}{% endfor %}{% endif %}"
    "<|eot_id|>{% endfor %}"
    "{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}")

_SPECS = [
    # --- Llama: both Llama 3.2 Vision models carry the text weights of Llama 3.1 8B *Instruct*,
    # the base one included (compared on samples of public copies of the weights), so the base
    # model's text-only partner is the Instruct model in plain format, llama31-8b-it-plain.
    ModelSpec("llama31-8b", "meta-llama/Llama-3.1-8B", "causal", "plain", "llama", "llm"),
    ModelSpec("llama31-8b-it-plain", "meta-llama/Llama-3.1-8B-Instruct", "causal", "plain", "llama", "llm"),
    ModelSpec("llama32v-11b", "meta-llama/Llama-3.2-11B-Vision", "vlm", "plain", "llama", "vlm",
              plain_text="<|begin_of_text|>{context}",
              plain_image="<|image|><|begin_of_text|>{context}",
              production_template="<|image|><|begin_of_text|>Question: {question} Answer:"),
    ModelSpec("llama31-8b-it", "meta-llama/Llama-3.1-8B-Instruct", "causal", "chat", "llama-it", "llm"),
    # llama31-8b-it uses its default system header; the pair below is matched on having none.
    ModelSpec("llama31-8b-it-nosys", "meta-llama/Llama-3.1-8B-Instruct", "causal", "chat", "llama32-it", "llm",
              chat_kwargs={"chat_template": LLAMA_CHAT}),
    ModelSpec("llama32v-11b-it", "meta-llama/Llama-3.2-11B-Vision-Instruct", "vlm", "chat", "llama32-it", "vlm",
              chat_kwargs={"chat_template": LLAMA_CHAT}),
    # --- Qwen2.5 / Qwen2.5-VL (instruct only for VL) ----------------------------------------
    ModelSpec("qwen25-3b-it", "Qwen/Qwen2.5-3B-Instruct", "causal", "chat", "qwen25-3b", "llm", system_prompt=QWEN_SYSTEM),
    ModelSpec("qwen25vl-3b", "Qwen/Qwen2.5-VL-3B-Instruct", "vlm", "chat", "qwen25-3b", "vlm", system_prompt=QWEN_SYSTEM),
    ModelSpec("qwen25-7b-it", "Qwen/Qwen2.5-7B-Instruct", "causal", "chat", "qwen25-7b", "llm", system_prompt=QWEN_SYSTEM),
    ModelSpec("qwen25vl-7b", "Qwen/Qwen2.5-VL-7B-Instruct", "vlm", "chat", "qwen25-7b", "vlm", system_prompt=QWEN_SYSTEM),
    ModelSpec("qwen25-32b-it", "Qwen/Qwen2.5-32B-Instruct", "causal", "chat", "qwen25-32b", "llm", system_prompt=QWEN_SYSTEM,
              note="A100/H100"),
    ModelSpec("qwen25vl-32b", "Qwen/Qwen2.5-VL-32B-Instruct", "vlm", "chat", "qwen25-32b", "vlm", system_prompt=QWEN_SYSTEM,
              note="A100/H100"),
    # --- Qwen3 / Qwen3-VL ----------------------------------------------------------------------
    ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", "causal", "chat", "qwen3-8b", "llm",
              chat_kwargs={"enable_thinking": False},
              note="Template adds an empty <think></think> block; Qwen3-VL-Instruct's does not"),
    ModelSpec("qwen3vl-8b", "Qwen/Qwen3-VL-8B-Instruct", "vlm", "chat", "qwen3-8b", "vlm"),
    # --- Gemma 3: one set of weights, run with and without the image ---------------------------
    ModelSpec("gemma3-4b-pt", "google/gemma-3-4b-pt", "vlm", "plain", "gemma3-4b", "vlm",
              plain_text="<bos>{context}", plain_image="<bos><start_of_image>{context}",
              production_template="<bos><start_of_image>Question: {question} Answer:"),
    ModelSpec("gemma3-4b-it", "google/gemma-3-4b-it", "vlm", "chat", "gemma3-4b-it", "vlm"),
    ModelSpec("gemma3-12b-pt", "google/gemma-3-12b-pt", "vlm", "plain", "gemma3-12b", "vlm",
              plain_text="<bos>{context}", plain_image="<bos><start_of_image>{context}",
              production_template="<bos><start_of_image>Question: {question} Answer:"),
    # --- PaliGemma family: Gemma-2B -> PaliGemma-3B -> no-image fine-tune ----------------------
    # All three score the same caption-style sentences, so the family's comparisons use identical text.
    ModelSpec("gemma-2b", "google/gemma-2b", "causal", "plain", "paligemma", "llm", caption_style=True),
    ModelSpec("paligemma-3b", "google/paligemma-3b-pt-224", "paligemma", "plain", "paligemma", "vlm",
              production_template="answer en {question}", caption_style=True,
              note="Without an image this scores PaliGemma's own language model (prefix-LM attention kept)"),
    ModelSpec("pali-nolora", "chaley22/pali-captioning-lm-nolora", "causal", "plain", "paligemma", "lm-noimage",
              tokenizer_id="google/gemma-2b",  # as in grounded-adp; same text tokens as PaliGemma's tokenizer
              plain_text="<bos>caption en\n{context}", caption_style=True,
              note="Format per the developer: '<bos>caption en\\n' + caption, prefix not scored. "
                   "Validated with scripts/check_pali_nolora.py: matches the reference surprisals "
                   "('a' first = 0.405 vs 0.408); without <bos> the prefix is not recognised"),
    # --- Tiny pair for smoke tests (SmolVLM-256M is built on SmolLM2-135M) ---------------------
    ModelSpec("smollm2-135m-it", "HuggingFaceTB/SmolLM2-135M-Instruct", "causal", "chat", "smol", "llm"),
    ModelSpec("smolvlm-256m-it", "HuggingFaceTB/SmolVLM-256M-Instruct", "vlm", "chat", "smol", "vlm"),
]

# Plain-format versions of the chat models, to separate the effect of the chat format from that of
# the model: same weights, but the sentence follows the picture directly, as for the base models.
# Run on the main items only (see run_all.sh). Qwen has no BOS token; its training documents are
# separated by <|endoftext|>, so that starts the text (its chat tokenizer's EOS is <|im_end|>).
_PLAIN_FORMATS = {
    "qwen": ("<|endoftext|>{context}", "<|endoftext|><|vision_start|><|image_pad|><|vision_end|>{context}"),
    "gemma3": ("<bos>{context}", "<bos><start_of_image>{context}"),
    "llama32v": ("<|begin_of_text|>{context}", "<|image|><|begin_of_text|>{context}"),
}
_PLAIN_VERSIONS = ["qwen25-3b-it", "qwen25-7b-it", "qwen25-32b-it", "qwen3-8b",
                   "qwen25vl-3b", "qwen25vl-7b", "qwen25vl-32b", "qwen3vl-8b",
                   "gemma3-4b-it", "llama32v-11b-it"]


def _plain_version(s: ModelSpec) -> ModelSpec:
    text, image = next(v for k, v in _PLAIN_FORMATS.items() if s.key.startswith(k))
    return replace(s, key=f"{s.key}-plain", fmt="plain", family=f"{s.family}-plain", system_prompt=None,
                   chat_kwargs={}, plain_text=text, plain_image=image if s.kind == "vlm" else None,
                   note=f"{s.key} without the chat format")


MODELS = {s.key: s for s in _SPECS}
MODELS.update({v.key: v for v in (_plain_version(MODELS[k]) for k in _PLAIN_VERSIONS)})


def get_spec(key: str) -> ModelSpec:
    if key not in MODELS:
        raise SystemExit(f"Unknown model '{key}'. Known: {', '.join(MODELS)}")
    return MODELS[key]


def default_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    return "cpu", torch.float32


def load(spec: ModelSpec, dtype=None):
    """Return (model, processor_or_tokenizer)."""
    from transformers import (AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor,
                              AutoTokenizer)

    device, default_dtype = default_device_and_dtype()
    if device == "cpu" and not os.environ.get("PREPALT_ALLOW_CPU"):
        raise SystemExit(
            f"CUDA is not available (torch {torch.__version__}, built for CUDA {torch.version.cuda}). "
            "Check torch's warnings above, e.g. a driver too old for this build: install a torch "
            "wheel matching your driver. Set PREPALT_ALLOW_CPU=1 to run on CPU anyway.")
    print(f"Loading {spec.hf_id} on {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""), flush=True)
    dtype = dtype or default_dtype
    kwargs = dict(dtype=dtype, trust_remote_code=spec.trust_remote_code)
    if device == "cuda":
        kwargs["device_map"] = "auto"

    if spec.kind == "causal":
        tok = AutoTokenizer.from_pretrained(spec.tokenizer_id or spec.hf_id, trust_remote_code=spec.trust_remote_code)
        model = AutoModelForCausalLM.from_pretrained(spec.hf_id, **kwargs)
        proc = tok
    else:
        proc = AutoProcessor.from_pretrained(spec.tokenizer_id or spec.hf_id, trust_remote_code=spec.trust_remote_code)
        model = AutoModelForImageTextToText.from_pretrained(spec.hf_id, **kwargs)
    offloaded = {d for d in getattr(model, "hf_device_map", {}).values() if d in ("cpu", "disk")}
    if device == "cuda" and offloaded:
        raise SystemExit(f"{spec.key} does not fit on this GPU (parts were placed on {', '.join(sorted(offloaded))}, "
                         "which would be extremely slow). Use a GPU with more memory.")
    model.eval()
    return model, proc
