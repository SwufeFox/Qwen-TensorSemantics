"""Read two named, time-aligned tensor channels in Qwen's native answer vocabulary."""
from math import sqrt

import torch
from torch import nn

from tensor_semantics.qwen import chat_frame


class TensorReader(nn.Module):
    """Encode six chronological ten-session patches and one global summary."""

    patch_size = 10
    patch_count = 6
    token_count = patch_count + 1

    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.register_buffer("within_patch", torch.linspace(-1, 1, self.patch_size).view(1, 1, -1, 1),
                             persistent=False)
        self.pointwise = nn.Sequential(nn.Linear(5, width), nn.GELU(), nn.Linear(width, width))
        self.global_mlp = nn.Sequential(nn.Linear(self.patch_count * width, width), nn.GELU(),
                                        nn.Linear(width, width))
        self.token_norm = nn.LayerNorm(width)
        self.aux_head = nn.Linear(width, 2)

    def forward(self, values):
        if values.ndim != 3 or values.shape[1:] != (self.patch_count * self.patch_size, 2):
            raise ValueError("expected [batch, 60, 2] time-aligned values")
        values = values.float()
        observed = torch.isfinite(values)
        finite = torch.where(observed, values, 0.0)
        count = observed.sum(dim=1, keepdim=True).clamp_min(1)
        # Subtracting a reference first gives exactly zero variance for a constant
        # channel, even when summing many copies of its value incurs rounding.
        first = observed.int().argmax(dim=1, keepdim=True)
        delta = torch.where(observed, finite - finite.gather(1, first), 0.0)
        centered = torch.where(observed, delta - delta.sum(dim=1, keepdim=True) / count, 0.0)
        variance = centered.square().sum(dim=1, keepdim=True) / count
        scale = torch.where(variance > 0, variance, 1.0).rsqrt()
        standardized = centered * scale

        paired = torch.cat((standardized, observed), dim=-1).reshape(-1, self.patch_count, self.patch_size, 4)
        position = self.within_patch.expand(values.shape[0], self.patch_count, -1, -1)
        points = torch.cat((paired, position), dim=-1).to(self.pointwise[0].weight.dtype)
        patches = self.pointwise(points).mean(dim=2)
        global_state = self.global_mlp(patches.flatten(1))
        return self.token_norm(torch.cat((patches, global_state.unsqueeze(1)), dim=1))

    def aux_logits(self, values):
        """Return correlation and trend logits for numeric pretraining."""
        return self.aux_head(self(values)[:, -1])


class TensorQwen(nn.Module):
    """Insert seven learned numeric embeddings into a Qwen user message."""

    def __init__(self, lm, tokenizer, reader=None):
        super().__init__()
        self.lm = lm
        self.tokenizer = tokenizer
        embedding = lm.get_input_embeddings()
        device = embedding.weight.device
        self.reader = (TensorReader() if reader is None else reader).to(device)
        self.connector = nn.Linear(self.reader.width, embedding.embedding_dim, bias=False, device=device)
        # Unit-RMS reader states enter at the scale of native text embeddings.
        nn.init.normal_(self.connector.weight, std=lm.config.initializer_range / sqrt(self.reader.width))
        lm.get_output_embeddings().requires_grad_(False)

        chat_start, self.chat_end = chat_frame(tokenizer)
        prefix = tokenizer.encode(chat_start + "60 sessions, oldest first:\n", add_special_tokens=False)
        self.register_buffer("prefix_ids", torch.tensor(prefix, dtype=torch.long, device=device), persistent=False)
        self.true_id, self.false_id = (self._answer_id(word) for word in ("true", "false"))

    def _answer_id(self, word):
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if (len(ids) != 1 or ids[0] >= self.tokenizer.vocab_size
                or self.tokenizer.decode(ids, clean_up_tokenization_spaces=False) != word):
            raise ValueError(f"expected one original vocabulary token for {word!r}")
        return ids[0]

    def forward(self, values_tensor, names_list, questions_list, *, blank=False):
        batch_size = values_tensor.shape[0]
        if (values_tensor.shape != (batch_size, 60, 2) or not batch_size
                or len(names_list) != batch_size or len(questions_list) != batch_size):
            raise ValueError("expected a nonempty [batch, 60, 2] tensor with one field pair and question per row")
        text = [f"\nColumn 1: {left}\nColumn 2: {right}\n{question}\nAnswer true or false.{self.chat_end}"
                for (left, right), question in zip(names_list, questions_list, strict=True)]
        suffixes = self.tokenizer(text, add_special_tokens=False, return_attention_mask=False)["input_ids"]
        lengths = [len(suffix) for suffix in suffixes]
        longest = max(lengths)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        device = self.prefix_ids.device
        ids = torch.tensor([suffix + [pad_id] * (longest - length)
                            for suffix, length in zip(suffixes, lengths, strict=True)], device=device)
        embedding = self.lm.get_input_embeddings()
        prefix = embedding(self.prefix_ids).expand(batch_size, -1, -1)
        if blank:
            numeric = prefix.new_zeros((batch_size, self.reader.token_count, prefix.shape[-1]))
        else:
            numeric = self.connector(self.reader(values_tensor.to(device))).to(prefix.dtype)
        inputs = torch.cat((prefix, numeric, embedding(ids)), dim=1)
        lengths = torch.tensor(lengths, device=device) + prefix.shape[1] + numeric.shape[1]
        mask = torch.arange(inputs.shape[1], device=device) < lengths[:, None]
        hidden = self.lm.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False).last_hidden_state
        last = hidden[torch.arange(batch_size, device=device), lengths - 1]
        return self.lm.get_output_embeddings()(last).float()
