"""Sentence log-probabilities and free production for LLMs and VLMs.

The prompt (system/user turns, image, description) is encoded once; each candidate
sentence is tokenized on its own and appended, so every candidate is scored against
exactly the same prompt tokens. Only the sentence tokens are scored (no end-of-turn).
"""

import torch

from .data import Item
from .models import ModelSpec


def _needs_space(prompt_text: str) -> bool:
    """Whether the sentence should start with a space after this prompt text."""
    if not prompt_text or prompt_text[-1].isspace() or prompt_text.endswith(">"):
        return False
    return True


class Scorer:
    def __init__(self, spec: ModelSpec, model, proc):
        self.spec = spec
        self.model = model
        self.proc = proc
        self.tok = proc if spec.kind == "causal" else proc.tokenizer
        self._logits_to_keep_ok = spec.kind != "paligemma"

    # ------------------------------------------------------------------ prompts
    def _user_text(self, item: Item, context: str | None, question: str | None = None) -> str:
        q = question or item.question()
        return f"{context}\n\n{q}" if context else q

    def _messages(self, item: Item, image, context: str | None, question: str | None = None):
        vision = self.spec.kind != "causal"
        msgs = []
        if self.spec.system_prompt:
            sys_content = [{"type": "text", "text": self.spec.system_prompt}] if vision else self.spec.system_prompt
            msgs.append({"role": "system", "content": sys_content})
        if vision:
            content = ([{"type": "image"}] if image is not None else []) + [
                {"type": "text", "text": self._user_text(item, context, question)}]
        else:
            content = self._user_text(item, context, question)
        msgs.append({"role": "user", "content": content})
        return msgs

    def prompt_text(self, item: Item, image, context: str | None, question: str | None = None) -> str:
        """The prompt as a string (image placeholders unexpanded); also used for logging."""
        s = self.spec
        if s.kind == "paligemma":
            prefix = f"{context} {s.prefix}" if context else s.prefix
            return ("<image>" if image is not None else "") + "<bos>" + prefix + "\n"
        if s.fmt == "chat":
            render = self.proc.apply_chat_template
            return render(self._messages(item, image, context, question), add_generation_prompt=True,
                          tokenize=False, **s.chat_kwargs)
        template = s.plain_image if image is not None else s.plain_text
        if image is not None and template is None:
            raise ValueError(f"{s.key}: plain format with an image needs plain_image")
        return template.format(context=context or "") if template else (context or "")

    # ----------------------------------------------------------------- encoding
    def _encode_prompt(self, item: Item, image, context: str | None, question: str | None = None):
        """Model inputs for the prompt alone, as a dict of [1, L] tensors (plus image tensors)."""
        s = self.spec
        text = self.prompt_text(item, image, context, question)

        if s.kind == "causal":
            if s.fmt == "chat" or s.plain_text:
                ids = self.tok(text, add_special_tokens=False).input_ids
            else:
                ids = self.tok(text, add_special_tokens=True).input_ids
                if self.tok.bos_token_id is None or not ids or ids[0] != self.tok.bos_token_id:
                    # e.g. Qwen adds no BOS: start the document with EOS so the first word is scored
                    ids = [self.tok.eos_token_id] + ids
            return {"input_ids": torch.tensor([ids])}, text

        if s.kind == "paligemma":
            prefix = f"{context} {s.prefix}" if context else s.prefix
            if image is not None:
                enc = dict(self.proc(text=[prefix], images=[image], return_tensors="pt"))
            else:
                ids = [self.tok.bos_token_id] + self.tok(prefix + "\n", add_special_tokens=False).input_ids
                enc = {"input_ids": torch.tensor([ids])}
            enc.setdefault("token_type_ids", torch.zeros_like(enc["input_ids"]))
            return enc, text

        images = [image] if image is not None else None
        enc = dict(self.proc(text=[text], images=images, add_special_tokens=False, return_tensors="pt"))
        return enc, text

    def _append_target(self, enc: dict, target_ids: list[int]):
        n = len(target_ids)
        t = torch.tensor([target_ids], dtype=enc["input_ids"].dtype)
        out = {}
        L = enc["input_ids"].shape[1]
        for k, v in enc.items():
            if k == "cross_attention_mask":
                # Llama 3.2 Vision: [1, L, images, tiles], which tokens see the picture. The
                # sentence sees what the prompt's last token sees.
                out[k] = torch.cat([v, v[:, -1:].expand(-1, n, -1, -1)], dim=1)
            elif not torch.is_tensor(v) or v.dim() != 2 or v.shape[1] != L or v.shape[0] != 1:
                out[k] = v  # image tensors and the like pass through
            elif k == "input_ids":
                out[k] = torch.cat([v, t], dim=1)
            elif k == "attention_mask":
                out[k] = torch.cat([v, torch.ones(1, n, dtype=v.dtype)], dim=1)
            elif k == "token_type_ids" and self.spec.kind == "paligemma":
                out[k] = torch.cat([v, torch.ones(1, n, dtype=v.dtype)], dim=1)  # suffix tokens
            else:
                out[k] = torch.cat([v, torch.zeros(1, n, dtype=v.dtype)], dim=1)
        out.setdefault("attention_mask", torch.ones_like(out["input_ids"]))
        if self.spec.kind == "paligemma":
            # token_type_ids (0 = image + prefix, 1 = sentence) give PaliGemma its prefix-LM mask:
            # full attention over the prefix, causal over the sentence. transformers 4.x also
            # required labels for that mask, so pass them too.
            labels = out["input_ids"].clone()
            labels[:, :L] = -100
            out["labels"] = labels
        return out

    def _to_device(self, inputs: dict) -> dict:
        dev = self.model.device
        dtype = self.model.dtype
        moved = {}
        for k, v in inputs.items():
            if torch.is_tensor(v):
                v = v.to(dev)
                if v.is_floating_point():
                    v = v.to(dtype)
            moved[k] = v
        return moved

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def score(self, item: Item, image, context: str | None, sentences: list[str]):
        """Return (prompt_text, [(sum_logprob, n_tokens), ...]) for each sentence."""
        enc, text = self._encode_prompt(item, image, context)
        lead = " " if _needs_space(text) else ""
        results = []
        for sentence in sentences:
            target = self.tok(lead + sentence, add_special_tokens=False).input_ids
            inputs = self._to_device(self._append_target(enc, target))
            n = len(target)
            logits = self._forward(inputs, keep=n + 1)
            logits = logits[0, -(n + 1):-1].float()
            tgt = torch.tensor(target, device=logits.device)
            lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt[:, None]).squeeze(-1)
            results.append((lp.sum().item(), n))
        return text, results

    def _forward(self, inputs: dict, keep: int):
        if self._logits_to_keep_ok:
            try:
                return self.model(**inputs, logits_to_keep=keep).logits
            except TypeError:
                self._logits_to_keep_ok = False
        return self.model(**inputs).logits

    # --------------------------------------------------------------- production
    @torch.no_grad()
    def generate(self, item: Item, image, n_samples: int, max_new_tokens: int = 40, batch: int = 25):
        """Sample free answers at temperature 1 with no truncation.

        The question names both objects ("Where is the bow in relation to the candle?"), as
        the human participants had both names printed under each picture (Zhang 2013).
        """
        s = self.spec
        question = item.production_question()
        if s.kind == "paligemma":
            prefix = s.production_template.format(question=question)
            enc = dict(self.proc(text=[prefix], images=[image], return_tensors="pt"))
            text = prefix
        elif s.fmt == "chat":
            enc, text = self._encode_prompt(item, image, None, question=question)
        else:
            if not s.production_template:
                raise ValueError(f"{s.key}: plain-format production needs production_template")
            text = s.production_template.format(question=question)
            enc = dict(self.proc(text=[text], images=[image], add_special_tokens=False, return_tensors="pt"))
        inputs = self._to_device(enc)
        L = inputs["input_ids"].shape[1]
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        answers = []
        while len(answers) < n_samples:
            k = min(batch, n_samples - len(answers))
            out = self.model.generate(
                **inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
                max_new_tokens=max_new_tokens, num_return_sequences=k, pad_token_id=pad)
            answers += self.tok.batch_decode(out[:, L:], skip_special_tokens=True)
        return text, [a.strip() for a in answers]
