"""Load the text-only Qwen3.5 backbone and its shared LoRA adaptation."""
import json
import re
from pathlib import Path

import torch

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODEL_9B = "Qwen/Qwen3.5-9B"
REVISIONS = {MODEL_ID: REVISION, MODEL_9B: "c202236235762e1c871ad0ccb60c8ee5ba337b9a"}
HIDDEN_SIZES = {MODEL_ID: 2560, MODEL_9B: 4096}
LORA_RANK = 16
LORA_ALPHA = 32
LORA_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
ATTENTION_PROJECTIONS = {
    "full_attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
    "linear_attention": ("linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")),
}


def checkpoint_base(config):
    base = config.get("base")
    if base not in REVISIONS or config.get("revision") != REVISIONS[base]:
        raise ValueError(f"unsupported Qwen base/revision pair: {base}, {config.get('revision')}")
    return base


def model_source(source, base):
    if base not in REVISIONS:
        raise ValueError(f"unsupported Qwen base: {base}")
    if source is None or str(source) == base:
        return base
    path = Path(source)
    if not path.is_dir():
        raise ValueError(f"expected a local Qwen snapshot directory: {path}")
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    if text.get("hidden_size") != HIDDEN_SIZES[base] or text.get("num_hidden_layers") != 32:
        raise ValueError(f"snapshot {path} does not match {base} text dimensions")
    return str(path.resolve())


def model_runtime(base, device):
    return {"base": base, "hidden_size": HIDDEN_SIZES[base],
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None}


def _budgeted_ranks(costs, budget):
    rank, remainder = divmod(budget, sum(costs))
    if rank < 1:
        return [1] * len(costs)

    # Search all totals reachable with the two ranks bracketing the uniform budget.
    # One bit per projection records where to apply the higher rank.
    plans = {0: 0}
    for i, cost in enumerate(costs):
        for total, raised in list(plans.items()):
            plans.setdefault(total + cost, raised | (1 << i))
    best = min(plans, key=lambda total: (abs(total - remainder), total))
    if best != remainder:
        # An exact budget can also be possible with just one rank outside that pair.
        for i, cost in enumerate(costs):
            for step in (1, -1) if rank > 1 else (1,):
                raised = plans.get(remainder - step * cost)
                if raised is not None and bool(raised & (1 << i)) == (step > 0):
                    ranks = [rank + ((raised >> j) & 1) for j in range(len(costs))]
                    ranks[i] += step
                    return ranks
    raised = plans[best]
    return [rank + ((raised >> i) & 1) for i in range(len(costs))]


def _layer_indices(depth, layers):
    if isinstance(layers, int):
        if not 1 <= layers <= depth:
            raise ValueError("invalid number of adapted Qwen layers")
        return range(depth - layers, depth)
    if not layers or len(set(layers)) != len(layers) or any(not 0 <= i < depth for i in layers):
        raise ValueError("invalid Qwen adapter layer indices")
    return layers


def lora_ranks(model, layers, *, attention_lora=False):
    """Use the historical suffix budget for a count, or uniform ranks for explicit indices."""
    decoder = model.model.layers
    costs = {}
    ffn_budget = 0
    for i in _layer_indices(len(decoder), layers):
        groups = [("mlp", LORA_PROJECTIONS)]
        if attention_lora:
            groups.append(ATTENTION_PROJECTIONS[decoder[i].layer_type])
        for block, projections in groups:
            for projection in projections:
                path = f"model.layers.{i}.{block}.{projection}"
                module = model.get_submodule(path)
                cost = module.in_features + module.out_features
                costs[path] = cost
                if block == "mlp":
                    ffn_budget += LORA_RANK * cost
    ranks = (_budgeted_ranks(list(costs.values()), ffn_budget)
             if attention_lora and isinstance(layers, int) else [LORA_RANK] * len(costs))
    return dict(zip(costs, ranks, strict=True)), ffn_budget


def _lora_details(model, ranks, expected_parameters, ffn_budget, attention_lora):
    from peft.tuners.lora import LoraLayer

    wrapped = {name: module for name, module in model.named_modules() if isinstance(module, LoraLayer)}
    if wrapped.keys() != ranks.keys():
        raise ValueError(f"unexpected Qwen LoRA targets: missing={sorted(ranks.keys() - wrapped.keys())}, "
                         f"extra={sorted(wrapped.keys() - ranks.keys())}")
    for name, module in wrapped.items():
        if module.r["default"] != ranks[name] or module.scaling["default"] != LORA_ALPHA / LORA_RANK:
            raise ValueError(f"unexpected Qwen LoRA rank or scaling at {name}")
    observed_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if observed_parameters != expected_parameters:
        raise ValueError(f"Qwen LoRA parameter count: expected {expected_parameters}, got {observed_parameters}")
    return {"targets": ranks, "trainable_parameters": observed_parameters, "ffn_budget": ffn_budget,
            "alpha_over_rank": LORA_ALPHA / LORA_RANK, "attention_lora": attention_lora}


def load_qwen(source, revision, device, layers, nf4, *, attention_lora=False):
    from peft import LoraConfig, inject_adapter_in_model
    from transformers import BitsAndBytesConfig, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    dtype = torch.float32
    quantization = {}
    if nf4:
        quantization["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float32,
        )
    elif device.type == "cuda":
        if torch.cuda.get_device_capability(device)[0] < 8:
            raise ValueError("Qwen requires native bfloat16 or NF4 with float32 computation")
        dtype = torch.bfloat16
    config = Qwen3_5TextConfig.from_pretrained(source, revision=revision)
    if revision == REVISIONS[MODEL_9B]:
        config.tie_word_embeddings = False  # The 9B checkpoint has a separately trained lm_head.weight.
    indices = _layer_indices(config.num_hidden_layers, layers)
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        source, revision=revision, config=config, use_safetensors=True,
        key_mapping={r"^model\.language_model\.": "model."},
        dtype=dtype, device_map={"": device}, attn_implementation="sdpa",
        output_loading_info=True, **quantization,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Qwen text weights did not load completely: {loading}")
    model.requires_grad_(False)
    ranks, ffn_budget = lora_ranks(model, layers, attention_lora=attention_lora)
    expected_parameters = 0
    for name, rank in ranks.items():
        module = model.get_submodule(name)
        expected_parameters += rank * (module.in_features + module.out_features)
    if attention_lora and layers == 4 and expected_parameters != ffn_budget:
        raise ValueError("four-layer Attention+FFN must match the FFN-only scalar budget")
    if attention_lora:
        rank_pattern = {re.escape(name): rank for name, rank in ranks.items()}
        adapter = LoraConfig(
            r=LORA_RANK, lora_alpha=LORA_ALPHA,
            target_modules="(?:" + "|".join(rank_pattern) + ")",
            rank_pattern=rank_pattern,
            alpha_pattern={pattern: rank * (LORA_ALPHA // LORA_RANK) for pattern, rank in rank_pattern.items()},
        )
    else:
        adapter = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=list(LORA_PROJECTIONS),
                             layers_to_transform=list(indices),
                             layers_pattern="layers")
    inject_adapter_in_model(adapter, model)
    model.tensor_semantics_lora = _lora_details(model, ranks, expected_parameters, ffn_budget, attention_lora)
    # Train the small adapters in float32 so AdamW state and epsilon stay representable.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def chat_frame(tokenizer, *, thinking=False):
    marker = "__tensor_semantics_input__"
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=thinking)
    return tuple(prompt.split(marker))
