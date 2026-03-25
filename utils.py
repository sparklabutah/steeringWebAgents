"""Shared model loading and generation utilities."""

import gc
import json
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import env_flag, env_str

MODEL_PRESETS = {
    "gemma1b": "google/gemma-3-1b-it",
    "gemma4b": "google/gemma-3-4b-it",
}
DEFAULT_WEBSHOP_URL = env_str("WEBSHOP_URL")
DEFAULT_MODEL = env_str("MODEL")


def is_cuda_oom(err):
    text = str(err).lower()
    return isinstance(err, torch.OutOfMemoryError) or "cuda out of memory" in text


def retry_call(fn, *, attempts=3, delay=2.0, name="operation", should_retry=None):
    last_err = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as err:
            last_err = err
            if should_retry is not None and not should_retry(err):
                raise
            if attempt == attempts:
                break
            print(
                f"[RETRY] {name} failed ({attempt}/{attempts}): {err}",
                flush=True,
            )
            time.sleep(delay * attempt)
    raise RuntimeError(f"{name} failed after {attempts} attempts") from last_err


def atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_dump(obj, path, **kwargs):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp, path)


def cleanup_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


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


def parse_dtype(dtype_name):
    dtype_name = str(dtype_name).lower()
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float": torch.float32,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def model_load_dtype():
    return parse_dtype(env_str("MODEL_DTYPE"))


def resolve_model_device(device=None):
    raw = str(device or env_str("MODEL_DEVICE", "auto")).strip().lower()
    if raw == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if raw == "cpu":
        return "cpu"
    if raw == "cuda":
        raw = "cuda:0"
    if raw.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {raw}, but CUDA is not available")
        return raw
    raise ValueError(f"Unsupported MODEL_DEVICE/device: {raw}")


def model_device_map(device=None):
    model_device = resolve_model_device(device)
    if model_device == "cpu":
        return None
    return {"": model_device}


def load_model_and_tokenizer(model_name, device=None):
    model_name = str(resolve_model_name(model_name))
    local_only = env_flag("HF_LOCAL_ONLY")
    dtype = model_load_dtype()
    model_device = resolve_model_device(device)

    tokenizer = retry_call(
        lambda: AutoTokenizer.from_pretrained(model_name, local_files_only=local_only),
        name=f"load tokenizer {model_name}",
    )
    model = retry_call(
        lambda: AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=model_device_map(model_device),
            local_files_only=local_only,
        ),
        name=f"load model {model_name}",
        should_retry=lambda err: not is_cuda_oom(err),
    )
    if model_device == "cpu":
        model.to("cpu")
    model.eval()
    return model_name, tokenizer, model


def get_model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device(resolve_model_device())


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
