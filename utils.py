"""Shared model loading and generation utilities."""

import torch
from transformers import (
    AutoProcessor,
    Gemma3ForConditionalGeneration,
)

DEFAULT_WEBSHOP_URL = "http://100.97.124.94:3000"
MODEL_PRESETS = {
    "gemma1b": "google/gemma-3-1b-it",
    "gemma4b": "google/gemma-3-4b-it",
}
DEFAULT_MODEL = MODEL_PRESETS["gemma4b"]


def resolve_model_name(model_name):
    return MODEL_PRESETS.get(model_name, model_name)


def model_uses_chat_template(tokenizer):
    tok = base_tokenizer(tokenizer)
    return bool(
        getattr(tokenizer, "chat_template", None) or getattr(tok, "chat_template", None)
    )


def base_tokenizer(tokenizer):
    return tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer


def encode_text(tokenizer, text, add_special_tokens=False):
    return base_tokenizer(tokenizer).encode(text, add_special_tokens=add_special_tokens)


def decode_text(tokenizer, token_ids, skip_special_tokens=True):
    if hasattr(tokenizer, "decode"):
        return tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)
    return base_tokenizer(tokenizer).decode(
        token_ids, skip_special_tokens=skip_special_tokens
    )


def get_eos_token_id(tokenizer):
    return base_tokenizer(tokenizer).eos_token_id


def build_inputs(tokenizer, prompt, device):
    if model_uses_chat_template(tokenizer):
        inputs = base_tokenizer(tokenizer).apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
    else:
        inputs = tokenizer(prompt, return_tensors="pt")
    return {k: v.to(device) for k, v in inputs.items()}


def extract_action(text):
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line
    return text.strip()


def generation_eos_ids(tokenizer):
    eos_ids = [get_eos_token_id(tokenizer)]
    newline_ids = encode_text(tokenizer, "\n", add_special_tokens=False)
    if len(newline_ids) == 1 and newline_ids[0] not in eos_ids:
        eos_ids.append(newline_ids[0])
    if len(eos_ids) == 1:
        return eos_ids[0]
    return eos_ids


def model_load_dtype():
    if not torch.cuda.is_available():
        return torch.float32
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_model_and_tokenizer(model_name):
    model_name = str(resolve_model_name(model_name))
    tokenizer = AutoProcessor.from_pretrained(model_name)
    dtype = model_load_dtype()
    model = Gemma3ForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map={"": "cuda:0"} if torch.cuda.is_available() else None,
    )
    if not torch.cuda.is_available():
        model.to("cpu")
    return model_name, tokenizer, model


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_num_layers(model):
    cfg = (
        model.config.get_text_config()
        if hasattr(model.config, "get_text_config")
        else model.config
    )
    return cfg.num_hidden_layers


def get_model_layers(model):
    """Return transformer layer list (works for both CausalLM and ConditionalGeneration)."""
    if hasattr(model, "model"):
        m = model.model
        if hasattr(m, "language_model"):
            return m.language_model.layers
        if hasattr(m, "layers"):
            return m.layers
    raise AttributeError("Cannot find transformer layers on model")
