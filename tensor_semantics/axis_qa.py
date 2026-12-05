"""Select named tensor columns from question context and answer with TensorQwen."""
from functools import lru_cache
import re

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


@lru_cache(maxsize=256)
def _schema_matcher(names):
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("expected a nonempty schema of nonempty field names")
    order = sorted(range(len(names)), key=lambda index: -len(names[index]))
    alternatives = "|".join(f"({re.escape(names[index])})" for index in order)
    matcher = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE)
    # Check with the same Unicode case equivalence the search will actually use.
    if any(order[matcher.fullmatch(name).lastindex - 1] != index for index, name in enumerate(names)):
        raise ValueError("field names must be unique under case-insensitive matching")
    return matcher, order


def _question_parts(names, question):
    if isinstance(names, str) or not isinstance(question, str):
        raise ValueError("expected a schema of field names and a question string")
    matcher, order = _schema_matcher(tuple(names))
    parts = []
    end = 0
    for match in matcher.finditer(question):
        if match.start() > end:
            parts.append(question[end:match.start()])
        parts.append(order[match.lastindex - 1])
        end = match.end()
    if not parts:
        raise ValueError("question must explicitly mention at least one visible field name")
    if end < len(question):
        parts.append(question[end:])
    return parts


class _RolePointer(nn.Module):
    def __init__(self, input_width, device, marker_id, width=64):
        super().__init__()
        self.marker_id = marker_id
        options = {"device": device, "dtype": torch.float32}
        self.projection = nn.Linear(input_width, width, **options)
        self.context = nn.GRU(width, width, batch_first=True, bidirectional=True, **options)
        self.roles = nn.Linear(2 * width, 2, **options)
        self.null = nn.Linear(2 * width, 1, **options)

    def forward(self, schemas, questions, tokenizer, embedding):
        batch = len(schemas)
        if not batch or batch != len(questions):
            raise ValueError("expected one schema and question per batch row")
        parts = [_question_parts(names, question) for names, question in zip(schemas, questions, strict=True)]
        # Tokenize between mentions so that BPE merges with punctuation can never hide the marker.
        fragments = [part for row in parts for part in row if isinstance(part, str)]
        tokenized = iter(tokenizer(fragments, add_special_tokens=False, return_attention_mask=False)["input_ids"]
                         if fragments else ())
        rows, mentions = [], []
        for row_index, row in enumerate(parts):
            ids = []
            for part in row:
                if isinstance(part, str):
                    ids.extend(next(tokenized))
                else:
                    mentions.append((row_index, len(ids), part))
                    ids.append(self.marker_id)
            rows.append(ids)

        lengths = [len(ids) for ids in rows]
        longest = max(lengths)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
        device = embedding.weight.device
        ids = torch.tensor([row + [pad_id] * (longest - len(row)) for row in rows], device=device)
        row_indices, positions, columns = torch.tensor(mentions, device=device).unbind(dim=1)
        width = max(map(len, schemas))
        with torch.autocast(device_type=device.type, enabled=False):
            with torch.no_grad():
                text = embedding(ids).float()
            projected = self.projection(text)
            packed = pack_padded_sequence(projected, lengths, batch_first=True, enforce_sorted=False)
            context, final = self.context(packed)
            states, _ = pad_packed_sequence(context, batch_first=True)
            roles = self.roles(states[row_indices, positions])
            by_column = roles.new_full((batch * width, 2), -torch.inf)
            destinations = (row_indices * width + columns)[:, None].expand_as(roles)
            by_column.scatter_reduce_(0, destinations, roles, reduce="amax")
            named = by_column.view(batch, width, 2).transpose(1, 2)
            second_null = self.null(final.transpose(0, 1).reshape(batch, -1))
            nulls = torch.cat((torch.full_like(second_null, -torch.inf), second_null), dim=1)
            return torch.cat((named, nulls.unsqueeze(-1)), dim=2)


class AxisTensorQwen(nn.Module):
    """Route one or two explicit mentions to an existing numeric QA checkpoint."""

    def __init__(self, qa):
        super().__init__()
        self.qa = qa
        embedding = qa.lm.get_input_embeddings()
        marker = qa.tokenizer.encode("@", add_special_tokens=False)
        if len(marker) != 1:
            raise ValueError("expected @ to encode as one selector marker token")
        embedding.requires_grad_(False)
        self.router = _RolePointer(embedding.embedding_dim, embedding.weight.device, marker[0])
        self.true_id, self.false_id = qa.true_id, qa.false_id

    def pointer_logits(self, schemas, questions):
        """Return [batch, role, column or NULL] logits, masking absent candidates with -inf."""
        return self.router(schemas, questions, self.qa.tokenizer, self.qa.lm.get_input_embeddings())

    @staticmethod
    def choose(scores):
        """Pick the first field, then the highest scoring distinct second field or NULL."""
        if scores.ndim != 3 or scores.shape[1] != 2 or scores.shape[2] < 2 or not scores.shape[0]:
            raise ValueError("expected nonempty [batch, 2, schema width + 1] pointer logits")
        first_scores = scores[:, 0, :-1]
        first_max, first = first_scores.max(dim=1, keepdim=True)
        second_scores = scores[:, 1].scatter(1, first, -torch.inf)
        second_max, second = second_scores.max(dim=1, keepdim=True)
        valid = (first_max.isfinite() & second_max.isfinite()
                 & ((first_scores == first_max).sum(dim=1, keepdim=True) == 1)
                 & ((second_scores == second_max).sum(dim=1, keepdim=True) == 1))
        if not valid.all():
            raise ValueError("each role must have a unique, finite best available route")
        return torch.cat((first, second.masked_fill(second == first_scores.shape[1], -1)), dim=1)

    def answer_logits(self, values, schemas, questions, routes, *, blank=False):
        """Gather the selected columns and preserve the original question for native QA."""
        if (values.ndim != 3 or values.shape[1] != 60 or not values.is_floating_point()
                or not values.shape[0] or len(schemas) != values.shape[0] or len(questions) != len(schemas)
                or any(len(names) != values.shape[2] for names in schemas)):
            raise ValueError("expected floating [batch, 60, N] values, N names and a question for each row")
        if routes.shape != (len(schemas), 2) or routes.dtype != torch.long:
            raise ValueError("expected int64 [batch, 2] routes")
        pairs = []
        for names, (first, second) in zip(schemas, routes.tolist(), strict=True):
            if not 0 <= first < len(names) or not -1 <= second < len(names) or first == second:
                raise ValueError("expected distinct in-range routes, with -1 allowed only for the second role")
            pairs.append((names[first], names[second] if second >= 0 else ""))
        routes = routes.to(values.device)
        gathered = values.gather(2, routes.clamp_min(0)[:, None, :].expand(-1, values.shape[1], -1))
        gathered = gathered.masked_fill((routes == -1)[:, None, :], float("nan"))
        return self.qa(gathered, pairs, questions, blank=blank)

    def forward(self, values, schemas, questions, *, blank=False):
        routes = self.choose(self.pointer_logits(schemas, questions))
        return self.answer_logits(values, schemas, questions, routes, blank=blank), routes
