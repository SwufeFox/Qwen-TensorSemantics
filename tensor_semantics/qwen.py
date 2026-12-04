"""Load the text-only Qwen3.5 backbone and its shared LoRA adaptation."""
import torch

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
LORA_RANK = 16
LORA_ALPHA = 32
LORA_PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def load_qwen(source, revision, device, layers, nf4):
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
    if not 1 <= layers <= config.num_hidden_layers:
        raise ValueError("invalid number of adapted Qwen layers")
    model, loading = Qwen3_5ForCausalLM.from_pretrained(
        source, revision=revision, config=config, use_safetensors=True,
        key_mapping={r"^model\.language_model\.": "model."},
        dtype=dtype, device_map={"": device}, attn_implementation="sdpa",
        output_loading_info=True, **quantization,
    )
    if loading["missing_keys"] or loading["mismatched_keys"]:
        raise ValueError(f"Qwen text weights did not load completely: {loading}")
    model.requires_grad_(False)
    config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, target_modules=list(LORA_PROJECTIONS),
                        layers_to_transform=list(range(config.num_hidden_layers - layers, config.num_hidden_layers)),
                        layers_pattern="layers")
    inject_adapter_in_model(config, model)
    # Train the small adapters in float32 so AdamW state and epsilon stay representable.
    for parameter in model.parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def chat_frame(tokenizer):
    marker = "__tensor_semantics_input__"
    prompt = tokenizer.apply_chat_template([{"role": "user", "content": marker}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
    return tuple(prompt.split(marker))
