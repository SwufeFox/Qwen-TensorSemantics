from dataclasses import dataclass
from itertools import chain

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from .dataset import compact
from .protocol import visible
from .render import ordered_target, prompt_parts, raw_cell
from .qwen import MODEL_ID as QWEN, REVISION as QWEN_REVISION, chat_frame, load_qwen
from .target_weights import answer_token_weights
from .trend_trace import trace_target

BASE = "HuggingFaceTB/SmolLM2-135M"
REVISION = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
SUPPORTED_MODELS = {
    BASE: REVISION,
    "HuggingFaceTB/SmolLM2-135M-Instruct": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
    "HuggingFaceTB/SmolLM2-360M-Instruct": "a10cc1512eabd3dde888204e902eca88bddb4951",
    QWEN: QWEN_REVISION,
}


@dataclass
class Example:
    ids: list
    slots: list
    target: list
    target_weights: list | None = None


class NumericEncoder(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.element = nn.Sequential(nn.Linear(5, 48), nn.SiLU(), nn.Linear(48, 48))
        self.project = nn.Sequential(nn.Linear(52, 96), nn.SiLU(), nn.Linear(96, hidden))

    def forward(self, slots):
        elements, indices, metadata = [], [], []
        for i, (v, mask, length, norm) in enumerate(slots):
            is_set = length is not None
            if is_set:
                cells = sorted(zip(v[:length], mask[:length], strict=True),
                               key=lambda x: (visible(*x), x[0] if visible(*x) else 0))
            else:
                cells = [(v, mask)]
            offset, scale = norm["offset"], norm["scale"]
            metadata.append([float(is_set), len(cells), offset, scale])
            for raw, bit in cells:
                valid = visible(raw, bit)
                elements.append([raw if valid else 0., (raw - offset) / scale if valid else 0.,
                                 float(valid), offset, scale])
                indices.append(i)
        dev = self.project[0].weight.device
        pooled = torch.zeros((len(slots), 48), device=dev)
        if elements:
            reps = self.element(torch.tensor(elements, dtype=torch.float32, device=dev))
            pooled.index_add_(0, torch.tensor(indices, device=dev), reps)
        meta = torch.tensor(metadata, dtype=torch.float32, device=dev)
        pooled = pooled / meta[:, 1:2].clamp(min=1)
        return self.project(torch.cat([pooled, meta], dim=-1))


class Model(nn.Module):
    def __init__(self, variant, device, source=None, layers=4, output_order="answer_first",
                 trend_trace=False, answer_weight=1.0, question_last=False, *, base=BASE,
                 revision=REVISION, qwen_nf4=False):
        super().__init__()
        self.variant = variant
        self.output_order = output_order
        self.trend_trace = trend_trace
        self.answer_weight = answer_weight
        self.question_last = question_last
        if SUPPORTED_MODELS.get(base) != revision:
            raise ValueError("model and tokenizer revision must match a pinned base")
        self.model_spec = {"base": base, "revision": revision}
        repo = source or base
        self.tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
        self.device = torch.device(device)
        self.chat = None
        if base == QWEN:
            self.lm = load_qwen(repo, revision, self.device, layers, qwen_nf4)
            self.chat = chat_frame(self.tokenizer)
        else:
            self.lm = AutoModelForCausalLM.from_pretrained(
                repo, revision=revision, torch_dtype=torch.float32, attn_implementation="sdpa")
            if not 1 <= layers <= len(self.lm.model.layers):
                raise ValueError("invalid number of trainable language layers")
            self.lm.requires_grad_(False)
            for layer in self.lm.model.layers[-layers:]:
                layer.requires_grad_(True)
            self.lm.model.norm.requires_grad_(True)
            self.lm.to(self.device)
        self.numeric = NumericEncoder(self.lm.config.hidden_size).to(self.device) if variant == "B" else None
        self.eos = self.tokenizer.eos_token_id
        self.pad = self.eos
        self.placeholder = self.tokenizer.encode("@", add_special_tokens=False)[0]

    def encode(self, r, supervised=False):
        slots, ids = [], []
        chunks = []
        parts = prompt_parts(r, self.output_order, self.trend_trace, self.question_last)
        if self.chat:
            before, after = self.chat
            parts = chain((before,), parts, (after,))
        for part in parts:
            if isinstance(part, str) or self.numeric is None:
                chunks.append(part if isinstance(part, str) else raw_cell(part))
                continue
            ids.extend(self.tokenizer.encode("".join(chunks), add_special_tokens=False))
            chunks.clear()
            slots.append((len(ids), part))
            ids.append(self.placeholder)
        ids.extend(self.tokenizer.encode("".join(chunks), add_special_tokens=False))
        target_record = None
        if supervised:
            target_record = trace_target(r) if self.trend_trace else r["target"]
        output = ordered_target(target_record, self.output_order) if supervised else None
        return self._example(ids, slots, output)

    def encode_text(self, prompt, target=None):
        if self.chat:
            before, after = self.chat
            prompt = before + prompt + after
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        return self._example(ids, [], compact(target) if target is not None else None)

    def _example(self, ids, slots, output):
        target, weights = [], None
        if output is not None:
            if self.answer_weight == 1:
                target = self.tokenizer.encode(output, add_special_tokens=False)
            else:
                target, weights = answer_token_weights(self.tokenizer, output, self.answer_weight)
                weights.append(1.0)
            target.append(self.eos)
        if len(ids) + len(target) > self.lm.config.max_position_embeddings:
            raise ValueError("full example exceeds context limit")
        return Example(ids, slots, target, weights)

    def inputs(self, examples, training=False):
        sequences = [ex.ids + ex.target if training else ex.ids for ex in examples]
        width = max(map(len, sequences))
        rows, masks, slots, batch, pos = [], [], [], [], []
        for i, (ex, ids) in enumerate(zip(examples, sequences, strict=True)):
            extra = width - len(ids)
            before, after = (0, extra) if training else (extra, 0)
            rows.append([self.pad] * before + ids + [self.pad] * after)
            masks.append([0] * before + [1] * len(ids) + [0] * after)
            for j, vals in ex.slots:
                slots.append(vals)
                batch.append(i)
                pos.append(j + before)
        mask = torch.tensor(masks, device=self.device)
        emb = self.lm.get_input_embeddings()(torch.tensor(rows, device=self.device))
        if slots:
            values = self.numeric(slots)
            emb = emb.index_put((torch.tensor(batch, device=self.device), torch.tensor(pos, device=self.device)),
                                values.to(emb.dtype))
        return emb, mask

    def loss(self, examples):
        emb, mask = self.inputs(examples, training=True)
        hidden = self.lm.model(inputs_embeds=emb, attention_mask=mask, use_cache=False).last_hidden_state
        selected = torch.cat([hidden[i, len(ex.ids)-1:len(ex.ids)+len(ex.target)-1]
                              for i, ex in enumerate(examples)])
        labels = torch.tensor([y for ex in examples for y in ex.target], device=self.device)
        logits = self.lm.lm_head(selected).float()
        if self.answer_weight == 1:
            return nn.functional.cross_entropy(logits, labels)
        token_losses = nn.functional.cross_entropy(logits, labels, reduction="none")
        weights = torch.tensor([value for ex in examples for value in ex.target_weights],
                               device=self.device, dtype=token_losses.dtype)
        return (token_losses * weights).sum() / weights.sum()

    @torch.inference_mode()
    def decode(self, examples, max_new_tokens):
        self.eval()
        emb, mask = self.inputs(examples)
        ids = self.lm.generate(inputs_embeds=emb, attention_mask=mask, do_sample=False,
                               pad_token_id=self.pad, eos_token_id=self.eos, max_new_tokens=max_new_tokens)
        return self.tokenizer.batch_decode(ids, skip_special_tokens=True)

    def trainable(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}

    @torch.no_grad()
    def restore_parameters(self, weights):
        trained = self.trainable()
        if trained.keys() != weights.keys():
            raise ValueError("checkpoint parameters mismatch")
        for key, dest in trained.items():
            dest.copy_(weights[key])
