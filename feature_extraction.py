"""Feature extraction using GemmaScope-2 transcoders via SAELens.

Extracts sparse transcoder latent activations from trajectory prompts.
Uses forward hooks to capture MLP inputs (pre-MLP residual stream).

Usage:
  python feature_extraction.py --trajectories trajectories --out features
  python feature_extraction.py --trajectories trajectories --out features --layers 9,17,22
"""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from sae_lens import SAE
from tqdm import tqdm

from config import env_int, env_opt_path, env_str
from utils import (
    DEFAULT_MODEL,
    atomic_json_dump,
    build_inputs,
    cleanup_memory,
    get_model_device,
    get_model_layers,
    get_num_layers,
    load_model_and_tokenizer,
)


# SAELens release IDs for GemmaScope-2 transcoders
TRANSCODER_RELEASES = {
    "gemma1b": "gemma-scope-2-1b-it-transcoders-all",
    "gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "google/gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "gemma4b": "gemma-scope-2-4b-it-transcoders-all",
    "gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
    "google/gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
}

# Number of layers per model
MODEL_LAYERS = {
    "gemma1b": 26,
    "gemma-3-1b-it": 26,
    "google/gemma-3-1b-it": 26,
    "gemma4b": 34,
    "gemma-3-4b-it": 34,
    "google/gemma-3-4b-it": 34,
}


def get_transcoder_release(model_name: str) -> str:
    """Get SAELens release ID for model's transcoders."""
    for key, release in TRANSCODER_RELEASES.items():
        if key in model_name.lower():
            return release
    raise ValueError(f"No transcoder release found for model: {model_name}")


def transcoder_sae_id(layer: int, width: str = "16k", l0: str = "big") -> str:
    """Construct SAE ID for a transcoder layer."""
    return f"layer_{layer}_width_{width}_l0_{l0}"


@dataclass
class FeatureActivations:
    task_id: str
    step_idx: int
    strategy: str
    action_type: str
    raw_response: str
    action_arg: str
    # Sparse activations per layer: {layer_idx: {feature_idx: activation_value}}
    activations: dict[int, dict[int, float]]
    # Metadata
    num_active: dict[int, int]  # Number of active features per layer


def load_trajectory_steps(traj_dir: Path) -> list[dict]:
    """Load all trajectory step JSON files."""
    steps = []
    for path in sorted(traj_dir.glob("*_step*.json")):
        with open(path) as f:
            steps.append(json.load(f))
    return steps


def load_transcoders(
    release: str,
    layers: list[int],
    width: str = "16k",
    l0: str = "big",
    device: str = "cuda",
) -> dict[int, SAE]:
    """Load transcoders for specified layers using SAELens."""
    transcoders = {}
    print(f"[TC] Loading {len(layers)} transcoders from {release}...")
    for layer in tqdm(layers, desc="Loading transcoders"):
        sae_id = transcoder_sae_id(layer, width, l0)
        # Load to CPU first (safetensors device string issue), then move
        sae = SAE.from_pretrained(release=release, sae_id=sae_id, device="cpu")
        sae = sae.to(device)
        sae.eval()
        transcoders[layer] = sae
    return transcoders


class MLPInputCapture:
    """Hook-based capture of MLP input activations."""

    def __init__(self, layers: list[int]):
        self.layers = layers
        self.activations: dict[int, torch.Tensor] = {}
        self.handles = []

    def _make_hook(self, layer_idx: int):
        """Create a forward hook for capturing MLP input."""

        def hook(module, inputs, output):
            # inputs[0] is the hidden state input to MLP
            # Shape: (batch, seq_len, hidden_dim)
            self.activations[layer_idx] = inputs[0].detach()

        return hook

    def register(self, model):
        """Register hooks on all target MLP layers."""
        layers_module = get_model_layers(model)
        for layer_idx in self.layers:
            mlp = layers_module[layer_idx].mlp
            handle = mlp.register_forward_hook(self._make_hook(layer_idx))
            self.handles.append(handle)

    def remove(self):
        """Remove all registered hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def clear(self):
        """Clear captured activations."""
        self.activations = {}


def extract_features_single(
    model,
    tokenizer,
    transcoders: dict[int, SAE],
    step: dict,
    device: str,
    capture: MLPInputCapture,
) -> FeatureActivations:
    """Extract transcoder features for a single trajectory step."""
    prompt = step["full_prompt"]
    inputs = build_inputs(tokenizer, prompt, device)

    # Clear previous activations
    capture.clear()

    # Forward pass (hooks will capture MLP inputs)
    with torch.no_grad():
        model(**inputs)

    seq_len = inputs["input_ids"].shape[1]
    last_pos = seq_len - 1  # Last token position

    # Extract activations for each layer's transcoder
    activations = {}
    num_active = {}

    for layer_idx, transcoder in transcoders.items():
        # Get captured MLP input for this layer
        mlp_input = capture.activations[layer_idx]  # (batch, seq, hidden)
        h = mlp_input[:, last_pos, :].to(transcoder.device)  # (batch, hidden)

        # Encode through transcoder to get sparse latents
        z = transcoder.encode(h)  # (batch, d_sae)
        z = z.squeeze(0)  # (d_sae,)

        # Extract non-zero activations as sparse dict
        nonzero_mask = z > 0
        nonzero_indices = nonzero_mask.nonzero(as_tuple=True)[0]

        layer_acts = {}
        for idx in nonzero_indices.tolist():
            layer_acts[idx] = z[idx].item()

        activations[layer_idx] = layer_acts
        num_active[layer_idx] = len(layer_acts)

    return FeatureActivations(
        task_id=step["task_id"],
        step_idx=step["step_idx"],
        strategy=step["strategy"],
        action_type=step["action_type"],
        raw_response=step["raw_response"],
        action_arg=step["action_arg"],
        activations=activations,
        num_active=num_active,
    )


def extract_features_batch(
    model,
    tokenizer,
    transcoders: dict[int, SAE],
    steps: list[dict],
    device: str,
) -> list[FeatureActivations]:
    """Extract transcoder features for multiple trajectory steps."""
    results = []
    layers = list(transcoders.keys())

    # Set up MLP input capture hooks
    capture = MLPInputCapture(layers)
    capture.register(model)

    try:
        for step in tqdm(steps, desc="Extracting features"):
            feat = extract_features_single(
                model=model,
                tokenizer=tokenizer,
                transcoders=transcoders,
                step=step,
                device=device,
                capture=capture,
            )
            results.append(feat)
    finally:
        capture.remove()

    return results


def save_features(features: list[FeatureActivations], out_dir: Path):
    """Save extracted features to JSON files."""
    out_dir.mkdir(parents=True, exist_ok=True)

    for feat in features:
        filename = f"{feat.task_id}_{feat.strategy}_step{feat.step_idx}_features.json"
        path = out_dir / filename

        # Convert activations dict keys to strings for JSON
        data = asdict(feat)
        data["activations"] = {
            str(layer): {str(k): v for k, v in acts.items()}
            for layer, acts in feat.activations.items()
        }
        data["num_active"] = {str(k): v for k, v in feat.num_active.items()}

        atomic_json_dump(data, path)


def print_summary_stats(features: list[FeatureActivations], layers: list[int]):
    """Print summary statistics for extracted features."""
    if not features:
        return

    # Per-layer top-3 latents by magnitude (aggregated across all steps)
    print("\n[STATS] Top-3 latents per layer (by max magnitude across all steps):")
    for layer in layers:
        # Collect max activation per feature across all steps
        feat_max: dict[int, float] = {}
        for f in features:
            layer_acts = f.activations.get(layer, {})
            for feat_id, val in layer_acts.items():
                if feat_id not in feat_max or val > feat_max[feat_id]:
                    feat_max[feat_id] = val
        # Sort by magnitude, take top 3
        top3 = sorted(feat_max.items(), key=lambda x: -x[1])[:3]
        top3_str = ", ".join(f"{fid}={val:.1f}" for fid, val in top3)
        print(f"  Layer {layer}: {top3_str}")

    # Per-layer stats
    print("\n[STATS] Per-layer activation counts:")
    for layer in layers[:5]:  # Show first 5 layers
        counts = [f.num_active.get(layer, 0) for f in features]
        avg = sum(counts) / len(counts)
        print(f"  Layer {layer}: avg={avg:.1f} active features")
    if len(layers) > 5:
        print(f"  ... ({len(layers) - 5} more layers)")

    # Per-action-type stats
    print("\n[STATS] Per action type:")
    by_action = {}
    for f in features:
        action = f.action_type
        if action not in by_action:
            by_action[action] = []
        total = sum(f.num_active.values())
        by_action[action].append(total)

    for action, counts in sorted(by_action.items()):
        avg = sum(counts) / len(counts)
        print(f"  {action}: n={len(counts)}, avg_total_active={avg:.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--trajectories",
        type=str,
        default="trajectories",
        help="Directory containing trajectory JSON files",
    )
    parser.add_argument(
        "--out", type=str, default="features", help="Output directory for feature files"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="Model name (must match trajectory collection)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=env_str("MODEL_DEVICE", "auto"),
        help="Device: auto, cpu, cuda, or cuda:N",
    )
    parser.add_argument(
        "--layers",
        type=str,
        default=None,
        help="Comma-separated layer indices (default: all)",
    )
    parser.add_argument(
        "--width",
        type=str,
        default="16k",
        choices=["16k", "262k"],
        help="Transcoder width",
    )
    parser.add_argument(
        "--l0",
        type=str,
        default="big",
        choices=["big", "small"],
        help="Transcoder L0 sparsity variant",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default=None,
        choices=["react", "act_only"],
        help="Filter to specific strategy",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Limit number of steps to process"
    )
    args = parser.parse_args()

    traj_dir = Path(args.trajectories)
    out_dir = Path(args.out)

    # Load model
    print(f"[INIT] Loading {args.model} on {args.device}...")
    model_name, tokenizer, model = load_model_and_tokenizer(args.model, args.device)
    device = get_model_device(model)
    num_layers = get_num_layers(model)
    print(f"[INIT] {model_name}, {num_layers} layers, device={device}")

    # Determine layers
    if args.layers:
        layers = [int(x.strip()) for x in args.layers.split(",")]
    else:
        layers = list(range(num_layers))
    print(
        f"[INIT] Extracting features from {len(layers)} layers: {layers[:5]}...{layers[-5:] if len(layers) > 5 else ''}"
    )

    # Load transcoders
    release = get_transcoder_release(model_name)
    transcoders = load_transcoders(
        release=release,
        layers=layers,
        width=args.width,
        l0=args.l0,
        device=device,
    )

    # Load trajectory steps
    print(f"[DATA] Loading trajectories from {traj_dir}...")
    steps = load_trajectory_steps(traj_dir)
    print(f"[DATA] Loaded {len(steps)} trajectory steps")

    # Filter by strategy if specified
    if args.strategy:
        steps = [s for s in steps if s["strategy"] == args.strategy]
        print(f"[DATA] Filtered to {len(steps)} {args.strategy} steps")

    # Apply limit
    if args.limit:
        steps = steps[: args.limit]
        print(f"[DATA] Limited to {len(steps)} steps")

    # Skip already processed
    existing = set(
        p.stem.replace("_features", "") for p in out_dir.glob("*_features.json")
    )
    steps = [
        s
        for s in steps
        if f"{s['task_id']}_{s['strategy']}_step{s['step_idx']}" not in existing
    ]
    print(f"[DATA] {len(steps)} steps to process (skipped existing)")

    if not steps:
        print("[DONE] No steps to process")
        return

    # Extract features
    print(f"\n[EXTRACT] Processing {len(steps)} steps...")
    features = extract_features_batch(
        model=model,
        tokenizer=tokenizer,
        transcoders=transcoders,
        steps=steps,
        device=device,
    )

    # Save
    print(f"\n[SAVE] Writing {len(features)} feature files to {out_dir}...")
    save_features(features, out_dir)

    # Summary stats
    print_summary_stats(features, layers)

    cleanup_memory()
    print("\n[DONE]")


if __name__ == "__main__":
    main()
