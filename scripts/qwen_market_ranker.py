"""Encode one visible market window and score the fixed candidate catalog."""
from dataclasses import dataclass
from itertools import combinations, pairwise
from math import isfinite
from numbers import Integral

import torch
from torch import nn
from torch.nn import functional as F

from scripts.qwen_market_preflight import LOOKBACK, PATCH, catalog_text, market_prompt_parts

ARMS = ("text", "trained-block", "random-block")
MARKET_LAYERS = (11, 19, 23, 31)
PLACEHOLDER = "@"
_ASSET_COUNT = 30
_BLOCK_SLOTS = _ASSET_COUNT * (LOOKBACK // PATCH)
_BLOCK_FEATURES = 2 * PATCH
_CATALOG = catalog_text()
_CANDIDATE_LINES = _CATALOG.splitlines()
_CANONICAL_ORDER = tuple(range(len(_CANDIDATE_LINES)))
_CANDIDATE_INDICES = {line.split(" ", 1)[0]: i for i, line in enumerate(_CANDIDATE_LINES)}


@dataclass
class MarketExample:
    ids: list[int]
    positions: list[int]
    blocks: torch.Tensor | None = None
    block_start: int | None = None


def _candidate_indices(candidate_order):
    order = []
    for candidate in candidate_order:
        if isinstance(candidate, str):
            index = _CANDIDATE_INDICES.get(candidate)
        elif isinstance(candidate, Integral) and not isinstance(candidate, bool):
            index = int(candidate)
        else:
            index = None
        order.append(index)
    if len(order) != len(_CANONICAL_ORDER) or set(order) != set(_CANONICAL_ORDER):
        raise ValueError("candidate_order must be a permutation of the complete catalog")
    return order


def _readout_positions(encoding, cursor, order, shift=0):
    terminals = []
    for candidate in order:
        cursor += len(_CANDIDATE_LINES[candidate])
        terminals.append((candidate, cursor - 1))
        cursor += 1  # Intervening newline.
    if not terminals:
        terminals.append((0, cursor - 1))  # Read the last token of the perception question.
    positions = [None] * len(terminals)
    offsets = iter(enumerate(encoding.offsets))
    for index, terminal in terminals:
        for token, (start, stop) in offsets:
            if stop <= terminal:
                continue
            if start <= terminal:
                positions[index] = shift + token
            break
        if positions[index] is None:
            raise ValueError("tokenizer offsets do not cover the requested readout position")
    return positions


def _market_blocks(values, center, scale):
    blocks = []
    for column in zip(*values, strict=True):
        for start in range(0, LOOKBACK, PATCH):
            patch = column[start:start + PATCH]
            normalized = [0.0 if value is None else (float(value) - center) / scale for value in patch]
            observed = [float(value is not None) for value in patch]
            blocks.append(normalized + observed)
    return torch.tensor(blocks, dtype=torch.float32, device="cpu")


def encode_window(tokenizer, frame, window, assets, center, scale, *, use_blocks, candidate_order=None, question=None):
    """Encode one full window, with a question readout or canonical formula readouts."""
    if len(window) != LOOKBACK or len(assets) != _ASSET_COUNT or len(set(assets)) != _ASSET_COUNT:
        raise ValueError(f"expected {LOOKBACK} sessions and {_ASSET_COUNT} distinct assets")
    days, values = zip(*window, strict=True)
    if any(first >= second for first, second in pairwise(days)):
        raise ValueError("market dates must be strictly increasing")
    if any(len(row) != len(assets) for row in values):
        raise ValueError("each session must have one value per asset")
    if not isfinite(center) or not isfinite(scale) or scale <= 0:
        raise ValueError("market normalization requires a finite center and a positive finite scale")

    before, after = frame
    axes, payload, request = market_prompt_parts(days, assets, None if use_blocks else values, center, scale)
    if question is None:
        order = _CANONICAL_ORDER if candidate_order is None else _candidate_indices(candidate_order)
        catalog = _CATALOG if candidate_order is None else "\n".join(_CANDIDATE_LINES[i] for i in order)
    else:
        if candidate_order is not None or not question.strip():
            raise ValueError("a perception question requires nonempty text and no candidate order")
        order, catalog = (), ""
        request = "\n" + question.strip()
    prefix = before + axes
    suffix = request + catalog + after
    if not use_blocks:
        encoding = tokenizer.encode(prefix + payload + suffix, add_special_tokens=False)
        positions = _readout_positions(encoding, len(prefix) + len(payload) + len(request), order)
        return MarketExample(encoding.ids, positions)

    placeholder = tokenizer.encode(PLACEHOLDER, add_special_tokens=False).ids
    if len(placeholder) != 1:
        raise ValueError("the block placeholder @ must encode as one token")
    ids = tokenizer.encode(prefix, add_special_tokens=False).ids
    block_start = len(ids)
    ids.extend(placeholder * _BLOCK_SLOTS)
    encoding = tokenizer.encode(suffix, add_special_tokens=False)
    positions = _readout_positions(encoding, len(request), order, shift=len(ids))
    ids.extend(encoding.ids)
    return MarketExample(ids, positions, _market_blocks(values, center, scale), block_start)


class MarketRanker(nn.Module):
    """Read all formula-terminal states in one decoder pass for one market window."""

    def __init__(self, lm, placeholder_id, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(f"unknown market ranker arm {arm!r}")
        self.lm = lm
        self.arm = arm
        self.placeholder_id = placeholder_id
        weight = lm.get_input_embeddings().weight
        hidden = weight.shape[1]
        device = weight.device
        self.head = nn.Linear(hidden, 1, device=device, dtype=torch.float32)
        self.projector = None
        reference = None
        if arm != "text":
            if placeholder_id is None or not 0 <= placeholder_id < weight.shape[0]:
                raise ValueError("invalid block placeholder ID")
            reference = weight[placeholder_id].detach().float().norm()
            if not bool(torch.isfinite(reference) & (reference > 0)):
                raise ValueError("the block placeholder must have a finite positive embedding norm")
            self.projector = nn.Sequential(
                nn.Linear(_BLOCK_FEATURES, 64, device=device, dtype=torch.float32),
                nn.SiLU(),
                nn.Linear(64, hidden, device=device, dtype=torch.float32),
            )
            if arm == "random-block":
                self.projector.requires_grad_(False)
        self.register_buffer("numeric_reference_norm", reference, persistent=False)

    def _project_blocks(self, example):
        blocks = example.blocks
        if blocks is None or blocks.shape != (_BLOCK_SLOTS, _BLOCK_FEATURES):
            raise ValueError(f"expected block features of shape ({_BLOCK_SLOTS}, {_BLOCK_FEATURES})")
        device = self.head.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            raw = self.projector(blocks.to(device=device, dtype=torch.float32))
            norms = raw.norm(dim=-1, keepdim=True)
            aligned = raw * (self.numeric_reference_norm / norms.masked_fill(norms == 0, 1))
        return raw, aligned

    @torch.no_grad()
    def numeric_norm_stats(self, example):
        """Return per-slot L2 ratios before scaling and after casting for injection."""
        if self.projector is None:
            return {"before": [], "after": []}
        raw, aligned = self._project_blocks(example)
        dtype = self.lm.get_input_embeddings().weight.dtype
        injected = aligned.to(dtype).float()
        reference = self.numeric_reference_norm
        return {"before": (raw.norm(dim=-1) / reference).tolist(),
                "after": (injected.norm(dim=-1) / reference).tolist()}

    def forward(self, example):
        if len(example.positions) not in (1, len(_CANONICAL_ORDER)):
            raise ValueError("expected a question position or one position per catalog candidate")
        embedding = self.lm.get_input_embeddings()
        device = embedding.weight.device
        ids = torch.tensor(example.ids, dtype=torch.long, device=device).unsqueeze(0)
        if self.projector is None:
            if example.blocks is not None or example.block_start is not None:
                raise ValueError("the text arm requires a text example")
            inputs = {"input_ids": ids}
        else:
            start = example.block_start
            if start is None or not 0 <= start <= len(example.ids) - _BLOCK_SLOTS:
                raise ValueError("invalid start for the contiguous block positions")
            stop = start + _BLOCK_SLOTS
            if any(example.ids[i] != self.placeholder_id for i in range(start, stop)):
                raise ValueError("block positions must contain contiguous @ token IDs")
            _, aligned = self._project_blocks(example)
            embeddings = embedding(ids)
            # PEFT can mark the embedding output as a leaf that requires gradients.
            patches = aligned.to(embeddings.dtype).unsqueeze(0)
            inputs = {"inputs_embeds": torch.cat((embeddings[:, :start], patches, embeddings[:, stop:]), dim=1)}
        hidden = self.lm.model(**inputs, use_cache=False, return_dict=True).last_hidden_state
        positions = torch.tensor(example.positions, dtype=torch.long, device=device)
        states = hidden[0].index_select(0, positions)
        with torch.autocast(device_type=device.type, enabled=False):
            return self.head(states.float()).squeeze(-1)


def pairwise_loss(scores, labels):
    """Average logistic loss over the strictly ordered, defined label pairs of one date."""
    if scores.ndim != 1 or scores.numel() != len(labels):
        raise ValueError("scores and labels must be equally sized candidate vectors")
    defined = [(i, label) for i, label in enumerate(labels) if label is not None and isfinite(label)]
    pairs = []
    for (first, left), (second, right) in combinations(defined, 2):
        if left > right:
            pairs.append((first, second))
        elif right > left:
            pairs.append((second, first))
    scores = scores.float()
    if not pairs:
        return scores[:0].sum()
    higher, lower = torch.tensor(pairs, dtype=torch.long, device=scores.device).unbind(1)
    return F.softplus(scores[lower] - scores[higher]).mean()
