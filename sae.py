"""GemmaScope 2 SAE loading, encoding, and decoding."""

import json
import os

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from config import env_flag, env_path, env_str
from utils import retry_call

REPO = "google/gemma-scope-2-4b-it"


def _subfolder(layer, width, l0):
    return f"resid_post/layer_{layer}_width_{width}_l0_{l0}"


def load_sae(layer, width=None, l0=None, cache_dir=None):
    """Load full SAE weights and config."""
    width = width or env_str("WIDTH")
    l0 = l0 or env_str("L0")
    cache_dir = cache_dir or env_path("CACHE_DIR")
    subfolder = _subfolder(layer, width, l0)
    local_only = env_flag("HF_LOCAL_ONLY")
    params_path = retry_call(
        lambda: hf_hub_download(
            REPO,
            f"{subfolder}/params.safetensors",
            cache_dir=cache_dir,
            local_files_only=local_only,
        ),
        name=f"download SAE params {subfolder}",
    )
    config_path = retry_call(
        lambda: hf_hub_download(
            REPO,
            f"{subfolder}/config.json",
            cache_dir=cache_dir,
            local_files_only=local_only,
        ),
        name=f"download SAE config {subfolder}",
    )
    with open(config_path) as f:
        config = json.load(f)
    weights = {}
    with safe_open(params_path, framework="pt") as f:
        for k in f.keys():
            weights[k] = f.get_tensor(k)
    return weights, config


def load_decoder_direction(layer, width, latent_id, cache_dir=None):
    """Load a single SAE decoder direction w_dec[latent_id]."""
    cache_dir = cache_dir or env_path("CACHE_DIR")
    subfolder = _subfolder(layer, width, env_str("L0"))
    local_only = env_flag("HF_LOCAL_ONLY")
    params_path = retry_call(
        lambda: hf_hub_download(
            REPO,
            f"{subfolder}/params.safetensors",
            cache_dir=cache_dir,
            local_files_only=local_only,
        ),
        name=f"download decoder direction {subfolder}",
    )
    with safe_open(params_path, framework="pt") as f:
        w_dec = f.get_tensor("w_dec")
    direction = w_dec[latent_id].clone()
    norm = direction.norm().item()
    print(
        f"[SAE] decoder direction: layer={layer} width={width} "
        f"latent={latent_id} norm={norm:.4f}"
    )
    return direction, norm


def jumprelu_encode(x, weights):
    """JumpReLU: z = ReLU(x @ w_enc + b_enc) * (pre_act > threshold)."""
    pre_act = x @ weights["w_enc"] + weights["b_enc"]
    mask = (pre_act > weights["threshold"]).float()
    return F.relu(pre_act) * mask


def sae_decode(z, weights):
    """Reconstruct from SAE latents."""
    return z @ weights["w_dec"] + weights["b_dec"]
