"""Transcoder-based causal steering for WebShop agents.

Uses top causal latents from circuit discovery to steer model behavior.
Loads decoder directions from SAELens GemmaScope-2 transcoders.

This stage is an analysis adaptation. Steering itself should be evaluated as independent
inference on held-out tasks, but it depends on trajectories upstream to discover which
latents to steer. Keep rollout strategy matching, top-k selection, and alpha settings
fixed within any comparison suite.
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from config import env_int, env_opt_int, env_opt_path, env_opt_str, env_str
from steering import make_multi_steering_hook, make_steering_hook
from utils import (
    DEFAULT_MODEL,
    DEFAULT_WEBSHOP_URL,
    atomic_json_dump,
    build_inputs,
    cleanup_memory,
    decode_text,
    extract_action,
    generation_eos_ids,
    get_eos_token_id,
    get_model_device,
    get_model_layers,
    load_model_and_tokenizer,
    resolve_model_name,
)
from data_collection import ACT_ONLY_PROMPT
from webshop_env import REACT_PROMPT, WebshopEnv, set_url

TRANSCODER_RELEASES = {
    "gemma270m": "gemma-scope-2-270m-it-transcoders-all",
    "gemma-3-270m-it": "gemma-scope-2-270m-it-transcoders-all",
    "google/gemma-3-270m-it": "gemma-scope-2-270m-it-transcoders-all",
    "gemma1b": "gemma-scope-2-1b-it-transcoders-all",
    "gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "google/gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "gemma4b": "gemma-scope-2-4b-it-transcoders-all",
    "gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
    "google/gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
}


def set_determinism(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_transcoder_release(model_name):
    model_name = str(resolve_model_name(model_name))
    if model_name in TRANSCODER_RELEASES:
        return TRANSCODER_RELEASES[model_name]
    for key, release in TRANSCODER_RELEASES.items():
        if key in model_name.lower():
            return release
    raise ValueError(f"No transcoder release for model: {model_name}")


def load_circuit(circuit_path):
    """Load circuit discovery output (JSON or PT)."""
    path = Path(circuit_path)
    if path.suffix == ".pt":
        return torch.load(path, weights_only=False)
    with open(path) as f:
        return json.load(f)


def resolve_rollout_strategy(circuit, strategy=None):
    # Keep rollout prompting matched to the circuit's source strategy by default.
    if strategy:
        return strategy
    circuit_strategy = circuit.get("strategy")
    if circuit_strategy in {"react", "act_only"}:
        return circuit_strategy
    return "react"


def get_rollout_prompt(strategy):
    if strategy == "act_only":
        return ACT_ONLY_PROMPT
    return REACT_PROMPT


def extract_top_causal_latents(circuit, top_k):
    """Extract top-K causal latents from circuit output.

    Returns list of (layer, feature_id, score, mean_abs) tuples.
    mean_abs is the typical activation magnitude from act-grad prefiltering.
    """
    # Build lookup for mean_abs from top_latents (act-grad results)
    mean_abs_lookup = {}
    for node in circuit.get("top_latents", []):
        key = (node.get("layer"), node.get("feature_id"))
        mean_abs_lookup[key] = node.get("mean_abs", 1.0)

    # Use circuit nodes if available (ranked by attribution), else top_latents
    nodes = circuit.get("global_circuit", {}).get("nodes", [])
    if not nodes:
        nodes = circuit.get("top_latents", [])

    latents = []
    for node in nodes[:top_k]:
        layer = node.get("layer")
        feature_id = node.get("feature_id")
        score = node.get("score", node.get("act_grad_score", 0.0))
        mean_abs = node.get("mean_abs") or mean_abs_lookup.get((layer, feature_id), 1.0)
        if layer is not None and feature_id is not None:
            latents.append((layer, feature_id, score, mean_abs))
    return latents


def load_transcoder_decoder(release, layer, width, l0, device):
    """Load a single transcoder layer and return its decoder weights."""
    from sae_lens import SAE

    # Match circuit_discovery.py, which traces against the affine GemmaScope-2
    # transcoders via circuit-tracer.
    sae_id = f"layer_{layer}_width_{width}_l0_{l0}_affine"
    sae = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
    sae = sae.to(device)
    sae.eval()
    return sae


def build_steering_directions(latents, release, width, l0, device):
    """Build steering directions from transcoder decoder weights.

    Args:
        latents: list of (layer, feature_id, score, mean_abs) tuples
        release: SAELens transcoder release name
        width: transcoder width (e.g., "16k")
        l0: transcoder l0 (e.g., "big")
        device: torch device

    Returns:
        by_layer: dict[layer] -> list of (direction, mean_abs, feature_id)

    The steering vector for each feature is: mean_abs * W_dec[feature_id]
    This scales the decoder direction by typical activation magnitude.
    """
    layers_needed = sorted(set(layer for layer, _, _, _ in latents))
    transcoders = {}

    print(f"[STEER] Loading transcoders for layers {layers_needed}...", flush=True)
    for layer in layers_needed:
        transcoders[layer] = load_transcoder_decoder(release, layer, width, l0, device)

    by_layer = defaultdict(list)
    for layer, feature_id, score, mean_abs in latents:
        tc = transcoders[layer]
        # W_dec is (d_sae, d_model) - get the feature's decoder direction
        w_dec = tc.W_dec.data
        direction = w_dec[feature_id].clone().to(device)
        # Scale by mean activation magnitude
        scaled_direction = mean_abs * direction
        dir_norm = direction.norm().item()
        scaled_norm = scaled_direction.norm().item()
        by_layer[layer].append((scaled_direction, mean_abs, feature_id))
        print(
            f"  L{layer} f{feature_id}: score={score:.4f} mean_abs={mean_abs:.2f} "
            f"dir_norm={dir_norm:.4f} scaled_norm={scaled_norm:.2f}",
            flush=True,
        )

    # Cleanup transcoders
    del transcoders
    cleanup_memory()

    return dict(by_layer)


def run_episode(
    model,
    tokenizer,
    layers,
    env,
    session_id,
    directions_by_layer,
    init_prompt,
    alpha,
    max_steps,
    max_new_tokens,
    context_limit=6400,
):
    """Run one WebShop episode with causal steering.

    Args:
        directions_by_layer: dict[layer_idx] -> list of (scaled_direction, mean_abs, feature_id)
            scaled_direction is already mean_abs * W_dec[feature_id]
        alpha: steering multiplier (1.0 = add one "typical activation" worth)
    """
    action = "reset"
    prompt = ""
    steps = []
    hook_handles = []
    device = get_model_device(model)
    pad_token_id = get_eos_token_id(tokenizer)
    eos_token_id = generation_eos_ids(tokenizer)

    # Register steering hooks
    # Each direction is already scaled by mean_abs, so alpha=1 means "add typical activation"
    if alpha != 0 and directions_by_layer:
        for layer_idx, dir_list in directions_by_layer.items():
            pairs = [(d, alpha) for d, mean_abs, fid in dir_list]
            if len(pairs) == 1:
                hook = make_steering_hook(pairs[0][0], pairs[0][1], device)
            else:
                hook = make_multi_steering_hook(pairs, device)
            h = layers[layer_idx].register_forward_hook(hook)
            hook_handles.append(h)

    try:
        for step_i in range(max_steps):
            res = env.step(session_id, action)
            observation = res[0]

            if action.startswith("think"):
                observation = "OK."

            if step_i:
                prompt += f" {action}\nObservation: {observation}\n\nAction:"
            else:
                prompt += f"{observation}\n\nAction:"

            step_info = {
                "step": step_i,
                "action": action,
                "observation": observation[:200],
                "is_think": action.startswith("think["),
            }

            if res[2]:  # done
                step_info["reward"] = res[1]
                steps.append(step_info)
                break

            # Match the original ReAct/WebShop rollout rule: keep the few-shot prefix
            # intact and clip only old trajectory history from the left.
            full_prompt = init_prompt + prompt[-(context_limit - len(init_prompt)) :]
            inputs = build_inputs(tokenizer, full_prompt, device)

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_token_id,
                )

            generated = decode_text(
                tokenizer,
                out[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            action = extract_action(generated)
            steps.append(step_info)
    finally:
        for h in hook_handles:
            h.remove()

    reward = steps[-1].get("reward", 0.0) if steps else 0.0
    think_count = sum(1 for s in steps if s.get("is_think", False))
    act_count = sum(1 for s in steps if not s.get("is_think", False) and s["step"] > 0)

    return {
        "reward": reward,
        "n_steps": len(steps),
        "think_count": think_count,
        "act_count": act_count,
        "think_ratio": think_count / max(1, think_count + act_count),
        "action_sequence": [s["action"] for s in steps],
        "steps": steps,
    }


def run_steering_experiment(
    model,
    tokenizer,
    env,
    directions_by_layer,
    latent_info,
    rollout_strategy,
    alphas,
    episodes,
    max_steps,
    max_new_tokens,
    start_episode,
    out_dir,
    context_limit=6400,
):
    """Run steering experiment across multiple alphas and episodes."""
    layers = get_model_layers(model)
    init_prompt = get_rollout_prompt(rollout_strategy)
    os.makedirs(out_dir, exist_ok=True)

    results_path = os.path.join(out_dir, "results.json")
    results_by_alpha = {}

    # Resume from prior results if exists
    if os.path.exists(results_path):
        with open(results_path) as f:
            prior = json.load(f)
        results_by_alpha = prior.get("results_by_alpha", {})

    for alpha in alphas:
        alpha_key = str(alpha)
        if alpha_key in results_by_alpha:
            print(f"\n  --- alpha={alpha} already complete; skipping ---", flush=True)
            continue

        print(f"\n  --- alpha={alpha} ---", flush=True)
        ep_results = []

        for ep in range(episodes):
            session_id = f"fixed_{start_episode + ep}"
            print(f"    ep={ep} ({session_id})", end="", flush=True)

            result = run_episode(
                model,
                tokenizer,
                layers,
                env,
                session_id,
                directions_by_layer,
                init_prompt,
                alpha,
                max_steps,
                max_new_tokens,
                context_limit,
            )
            ep_results.append(result)
            print(
                f"  r={result['reward']:.2f} think={result['think_count']} "
                f"act={result['act_count']} steps={result['n_steps']}",
                flush=True,
            )
            cleanup_memory()

        rewards = [r["reward"] for r in ep_results]
        summary = {
            "alpha": alpha,
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "success_rate": float(np.mean([r > 0 for r in rewards])),
            "avg_think_ratio": float(np.mean([r["think_ratio"] for r in ep_results])),
            "avg_steps": float(np.mean([r["n_steps"] for r in ep_results])),
            "episodes": ep_results,
        }
        results_by_alpha[alpha_key] = summary

        print(
            f"  SUMMARY alpha={alpha}: avg_reward={summary['avg_reward']:.3f} "
            f"success={summary['success_rate']:.2f}",
            flush=True,
        )

        # Incremental save
        exp_data = {
            "latents": latent_info,
            "rollout_strategy": rollout_strategy,
            "results_by_alpha": results_by_alpha,
        }
        atomic_json_dump(exp_data, results_path, indent=2, default=str)
        cleanup_memory()

    return results_by_alpha


def main():
    parser = argparse.ArgumentParser(description="Causal steering with circuit latents")
    parser.add_argument(
        "--circuit", required=True, help="Path to circuit discovery output (JSON or PT)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=env_int("STEER_TOP_K", 3),
        help="Number of top causal latents to steer",
    )
    parser.add_argument(
        "--alphas",
        type=str,
        default=env_opt_str("ALPHAS") or "0,1,-1",
        help="Comma-separated alpha values",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=env_opt_int("EPISODES") or 10,
        help="Number of episodes per alpha",
    )
    parser.add_argument(
        "--strategy",
        choices=["react", "act_only"],
        default=None,
        help="Rollout prompt style. Defaults to the circuit's saved strategy.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--width", default=env_str("TRANSCODER_WIDTH", "16k"))
    parser.add_argument("--l0", default=env_str("TRANSCODER_L0", "big"))
    parser.add_argument("--max-steps", type=int, default=env_int("MAX_STEPS", 15))
    parser.add_argument(
        "--max-new-tokens", type=int, default=env_int("MAX_NEW_TOKENS", 64)
    )
    parser.add_argument(
        "--context-limit",
        type=int,
        default=env_int("CONTEXT_LIMIT", 6400),
        help="Character budget for rollout history, matching original ReAct WebShop.",
    )
    parser.add_argument(
        "--start-episode", type=int, default=env_int("STEER_START_EPISODE", 0)
    )
    parser.add_argument("--seed", type=int, default=env_int("SEED", 42))
    parser.add_argument("--url", default=DEFAULT_WEBSHOP_URL)
    parser.add_argument(
        "--out", default=env_opt_path("STEER_OUT") or "results/causal_steering"
    )
    args = parser.parse_args()

    set_determinism(args.seed)
    set_url(args.url)

    # Parse alphas
    alphas = [float(x.strip()) for x in args.alphas.split(",")]
    if 0 not in alphas:
        alphas = [0] + alphas

    # Load circuit and extract top causal latents
    print(f"[INIT] Loading circuit from {args.circuit}...", flush=True)
    circuit = load_circuit(args.circuit)
    rollout_strategy = resolve_rollout_strategy(circuit, args.strategy)
    latents = extract_top_causal_latents(circuit, args.top_k)
    if not latents:
        raise RuntimeError("No causal latents found in circuit file")

    print(f"[INIT] Selected {len(latents)} causal latents:", flush=True)
    for layer, fid, score, mean_abs in latents:
        print(f"  L{layer} f{fid}: score={score:.4f} mean_abs={mean_abs:.2f}")

    # Load model
    print(f"[INIT] Loading model {args.model}...", flush=True)
    t0 = time.time()
    model_name, tokenizer, model = load_model_and_tokenizer(args.model)
    device = get_model_device(model)
    print(f"[INIT] Model loaded in {time.time() - t0:.1f}s on {device}", flush=True)

    # Keep this decoder-direction construction fixed across runs. It is the repo's
    # adapted steering rule, not an original ReAct component.
    # Build steering directions from transcoders
    release = get_transcoder_release(model_name)
    directions_by_layer = build_steering_directions(
        latents, release, args.width, args.l0, device
    )

    # Prepare latent info for output
    latent_info = [
        {"layer": layer, "feature_id": fid, "score": score, "mean_abs": mean_abs}
        for layer, fid, score, mean_abs in latents
    ]

    # Run experiment
    env = WebshopEnv()
    circuit_name = Path(args.circuit).stem
    out_dir = os.path.join(args.out, f"{circuit_name}_top{args.top_k}")

    print(f"\n{'=' * 60}")
    print(f"CAUSAL STEERING EXPERIMENT")
    print(f"  Circuit: {args.circuit}")
    print(f"  Rollout strategy: {rollout_strategy}")
    print(f"  Top-K: {args.top_k}")
    print(f"  Alphas: {alphas}")
    print(f"  Episodes: {args.episodes}")
    print(f"  Output: {out_dir}")
    print(f"{'=' * 60}\n", flush=True)

    results = run_steering_experiment(
        model,
        tokenizer,
        env,
        directions_by_layer,
        latent_info,
        rollout_strategy,
        alphas,
        args.episodes,
        args.max_steps,
        args.max_new_tokens,
        args.start_episode,
        out_dir,
        args.context_limit,
    )

    # Print summary table
    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"{'Alpha':>8} {'Reward':>10} {'Success':>10} {'Steps':>8}")
    print("-" * 60)
    for alpha_key, s in results.items():
        print(
            f"{alpha_key:>8} {s['avg_reward']:>10.3f} "
            f"{s['success_rate']:>10.2%} {s['avg_steps']:>8.1f}"
        )
    print()


if __name__ == "__main__":
    main()
