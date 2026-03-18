"""SAE decoder-direction causal steering on WebShop ReAct agent."""

import argparse
import json
import os
import random
import time
from math import sqrt
from collections import defaultdict

import numpy as np
import torch

from config import env_int, env_opt_float, env_opt_int, env_opt_path, env_opt_str
from sae import load_decoder_direction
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
)
from webshop_env import REACT_PROMPT, WebshopEnv, set_url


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
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.backends.cudnn.allow_tf32 = False
    except Exception:
        pass
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def parse_latent_key(key):
    """Parse 'LAYER_WIDTH_ID' keys like 'L17_65k_1234'."""
    parts = key.split("_")
    if len(parts) != 3 or not parts[0].startswith("L"):
        raise ValueError(
            f"Invalid latent key: {key} (expected L{{layer}}_{{width}}_{{id}})"
        )
    return int(parts[0][1:]), parts[1], int(parts[2])


def parse_features(features_str):
    """Parse 'L17_65k_1234:1,L22_65k_5678:-1' -> list of (latent_key, alpha)."""
    specs = []
    for part in features_str.split(","):
        part = part.strip()
        if ":" in part:
            key, alpha = part.rsplit(":", 1)
            specs.append((key.strip(), float(alpha)))
        else:
            specs.append((part.strip(), None))  # alpha from --alphas
    return specs


def load_directions(feature_specs, cache_dir):
    """Load SAE decoder directions for all features, grouped by layer.

    Returns:
        by_layer: dict[layer_idx] -> list of (direction, alpha_multiplier, latent_key)
        all_keys: list of latent keys
    """
    by_layer = defaultdict(list)
    all_keys = []
    for latent_key, alpha_mult in feature_specs:
        layer, width, latent_id = parse_latent_key(latent_key)
        direction, dir_norm = load_decoder_direction(layer, width, latent_id, cache_dir)
        by_layer[layer].append((direction, alpha_mult, latent_key, dir_norm))
        all_keys.append(latent_key)
    return dict(by_layer), all_keys


def load_z_means(node_results_path):
    payload = torch.load(node_results_path, weights_only=False)
    width = payload["width"]
    data = payload["node_results"]
    out = {}
    for layer, result in data.items():
        z_mean = result["z_mean"]
        for latent_id, value in enumerate(z_mean.tolist()):
            out[f"L{layer}_{width}_{latent_id}"] = float(value)
    return out, width


def scale_feature_specs(feature_specs, z_means, alpha_percent):
    k = max(1, len(feature_specs))
    scale = alpha_percent / 100.0 / sqrt(k)
    scaled = []
    for key, sign_mult in feature_specs:
        if key not in z_means:
            raise KeyError(f"Missing z_mean for feature {key}")
        alpha_mult = sign_mult * abs(z_means[key]) * scale
        scaled.append((key, alpha_mult))
    return scaled


def run_episode_multi(
    model,
    tokenizer,
    layers,
    env,
    session_id,
    directions_by_layer,
    alpha,
    max_steps=None,
    max_new_tokens=None,
):
    """Run one WebShop ReAct episode with multi-feature, multi-layer steering.

    Args:
        directions_by_layer: dict[layer_idx] -> list of (direction, alpha_multiplier, key, norm)
        alpha: base alpha (scaled by each feature's alpha_multiplier)
    """
    if max_steps is None:
        max_steps = env_int("MAX_STEPS")
    if max_new_tokens is None:
        max_new_tokens = env_int("MAX_NEW_TOKENS")
    action = "reset"
    prompt = ""
    steps = []
    hook_handles = []
    device = get_model_device(model)
    pad_token_id = get_eos_token_id(tokenizer)
    eos_token_id = generation_eos_ids(tokenizer)

    if alpha != 0 and directions_by_layer:
        for layer_idx, dir_list in directions_by_layer.items():
            pairs = [(d, alpha * mult) for d, mult, _, _ in dir_list]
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

            full_prompt = REACT_PROMPT + prompt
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


def run_experiment(
    model,
    tokenizer,
    env,
    experiment_name,
    feature_specs,
    alphas,
    episodes,
    max_steps,
    max_new_tokens,
    start_episode,
    seed,
    cache_dir,
    out_dir,
    alpha_percent,
):
    """Run one experiment (possibly multi-feature) across all alphas and episodes."""
    print(f"\n{'=' * 70}")
    print(f"EXPERIMENT: {experiment_name}")
    features_desc = ", ".join(f"{k}(×{m})" for k, m in feature_specs)
    print(f"  Features: {features_desc}")
    print(f"  Alphas: {alphas}")
    print(f"={'=' * 70}", flush=True)

    all_keys = [key for key, _ in feature_specs]
    directions_by_layer = {}
    if any(alpha != 0 for alpha in alphas):
        directions_by_layer, all_keys = load_directions(feature_specs, cache_dir)
    layers = get_model_layers(model)

    exp_dir = os.path.join(out_dir, experiment_name)
    os.makedirs(exp_dir, exist_ok=True)

    results_path = os.path.join(exp_dir, "results.json")
    results_by_alpha = {}
    if os.path.exists(results_path):
        with open(results_path) as f:
            prior = json.load(f)
        results_by_alpha = prior.get("results_by_alpha", {})
    for alpha in alphas:
        if str(alpha) in results_by_alpha:
            print(f"\n  --- alpha={alpha} already complete; skipping ---", flush=True)
            continue
        print(f"\n  --- alpha={alpha} ---", flush=True)
        ep_results = []

        for ep in range(episodes):
            session_id = f"fixed_{start_episode + ep}"
            print(f"    ep={ep} ({session_id})", end="", flush=True)

            result = run_episode_multi(
                model,
                tokenizer,
                layers,
                env,
                session_id,
                directions_by_layer,
                alpha,
                max_steps,
                max_new_tokens,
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
            "seed": seed,
            "avg_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "success_rate": float(np.mean([r > 0 for r in rewards])),
            "avg_think_ratio": float(np.mean([r["think_ratio"] for r in ep_results])),
            "avg_steps": float(np.mean([r["n_steps"] for r in ep_results])),
            "episodes": ep_results,
        }
        results_by_alpha[str(alpha)] = summary

        print(
            f"  SUMMARY alpha={alpha}: avg_reward={summary['avg_reward']:.3f} "
            f"success={summary['success_rate']:.2f} "
            f"think_ratio={summary['avg_think_ratio']:.3f}",
            flush=True,
        )

        # Incremental save
        exp_data = {
            "experiment": experiment_name,
            "features": [{"key": k, "alpha_mult": m} for k, m in feature_specs],
            "alpha_percent": alpha_percent,
            "results_by_alpha": results_by_alpha,
        }
        atomic_json_dump(exp_data, results_path, indent=2, default=str)
        cleanup_memory()

    return results_by_alpha


def main():
    default_alphas = env_opt_str("ALPHAS")
    parser = argparse.ArgumentParser(description="SAE steering experiments on WebShop")
    parser.add_argument(
        "--latent", type=str, help="Single latent key (e.g. L17_65k_1234)"
    )
    parser.add_argument(
        "--features",
        type=str,
        help="Multi-feature spec: L17_65k_1234:1,L22_65k_5678:-1 "
        "(alpha after colon is multiplier, scaled by --alphas)",
    )
    parser.add_argument("--name", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=env_opt_int("EPISODES"))
    parser.add_argument(
        "--alphas",
        type=str,
        default=default_alphas,
        help="Comma-separated alpha sweep values",
    )
    parser.add_argument("--cache-dir", type=str, default=env_opt_path("CACHE_DIR"))
    parser.add_argument("--out-dir", type=str, default=env_opt_path("STEER_OUT"))
    parser.add_argument("--url", type=str, default=DEFAULT_WEBSHOP_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-steps", type=int, default=env_int("MAX_STEPS"))
    parser.add_argument("--max-new-tokens", type=int, default=env_int("MAX_NEW_TOKENS"))
    parser.add_argument(
        "--start-episode", type=int, default=env_int("STEER_START_EPISODE")
    )
    parser.add_argument("--seed", type=int, default=env_int("SEED"))
    parser.add_argument(
        "--node-results", type=str, default=env_opt_path("NODE_RESULTS")
    )
    parser.add_argument("--alpha-percent", type=float, default=None)
    args = parser.parse_args()

    if args.episodes is None:
        parser.error("Set EPISODES in .env or pass --episodes")
    if not args.alphas:
        parser.error("Set ALPHAS in .env or pass --alphas")
    if args.alpha_percent is None and args.node_results:
        args.alpha_percent = env_opt_float("ALPHA_PERCENT")

    set_url(args.url)
    set_determinism(args.seed)

    alphas = [float(x) for x in args.alphas.split(",")]
    if 0 not in alphas:
        alphas = [0] + alphas

    # Build experiment list: list of (name, feature_specs)
    experiments = []

    if args.features:
        specs = parse_features(args.features)
        # If alpha given in spec, use multiplier=1 and embed alpha in multiplier
        feature_specs = []
        for key, alpha_val in specs:
            if alpha_val is not None:
                # User specified per-feature alpha: use as multiplier
                feature_specs.append((key, alpha_val / 100.0))  # normalize
            else:
                feature_specs.append((key, 1.0))
        name = args.name or "+".join(k for k, _ in feature_specs)
        experiments.append((name, feature_specs))
    elif args.latent:
        # Legacy single-latent mode
        experiments.append((args.name or args.latent, [(args.latent, 1.0)]))
    else:
        parser.error("Provide --latent or --features")

    if args.alpha_percent is not None:
        if not args.node_results:
            parser.error("--alpha-percent requires --node-results")
        z_means, _ = load_z_means(args.node_results)
        experiments = [
            (name, scale_feature_specs(specs, z_means, args.alpha_percent))
            for name, specs in experiments
        ]

    print(f"[INIT] Loading model {args.model}...", flush=True)
    t0 = time.time()
    model_name, tokenizer, model = load_model_and_tokenizer(args.model)
    print(f"[INIT] Model loaded in {time.time() - t0:.1f}s", flush=True)

    env = WebshopEnv()
    all_results = {}

    for exp_name, feature_specs in experiments:
        results = run_experiment(
            model,
            tokenizer,
            env,
            exp_name,
            feature_specs,
            alphas,
            args.episodes,
            args.max_steps,
            args.max_new_tokens,
            args.start_episode,
            args.seed,
            args.cache_dir,
            args.out_dir,
            args.alpha_percent,
        )
        all_results[exp_name] = results

    # Comparison table
    print(f"\n{'=' * 80}")
    print("COMPARISON TABLE")
    print(f"{'=' * 80}")
    print(
        f"{'Experiment':<30} {'Alpha':>6} {'Reward':>8} {'Success':>8} "
        f"{'Think%':>8} {'Steps':>6}"
    )
    print("-" * 80)
    for exp_name, results in all_results.items():
        for alpha_str, s in results.items():
            print(
                f"{exp_name:<30} {alpha_str:>6} {s['avg_reward']:>8.3f} "
                f"{s['success_rate']:>8.2f} {s['avg_think_ratio']:>8.3f} "
                f"{s['avg_steps']:>6.1f}"
            )
        print()


if __name__ == "__main__":
    main()
