"""Representative-step circuit tracing for WebShop action selection.

Pipeline:
1. Load saved trajectory steps.
2. Sample a representative subset per action type.
3. Trace prompt-level attribution graphs using circuit-tracer (with built-in pruning).
4. Aggregate prompt-level nodes and edges into a global circuit.
"""

import argparse
from dataclasses import dataclass
import importlib
import json
import sys
import random
from collections import Counter, defaultdict
from pathlib import Path


import torch

from config import env_float, env_int, env_opt_int, env_opt_path, env_str
from utils import (
    DEFAULT_MODEL,
    atomic_json_dump,
    atomic_torch_save,
    build_inputs,
    cleanup_memory,
    get_model_device,
    get_num_layers,
    load_model_and_tokenizer,
    model_load_dtype,
    resolve_model_device,
)

VALID_ACTIONS = ["think", "search", "click"]


@dataclass
class CompactTraceGraph:
    prompt: str
    input_tokens: torch.Tensor
    feature_nodes: torch.Tensor
    logit_targets: list[str]
    logit_weights: torch.Tensor
    adjacency_matrix: torch.Tensor

    def to_pt(self, path):
        atomic_torch_save(
            {
                "prompt": self.prompt,
                "input_tokens": self.input_tokens,
                "feature_nodes": self.feature_nodes,
                "logit_targets": self.logit_targets,
                "logit_weights": self.logit_weights,
                "adjacency_matrix": self.adjacency_matrix,
            },
            path,
        )


def parse_layers(raw):
    if not raw:
        return None
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def parse_csv(raw):
    return [part.strip() for part in str(raw).split(",") if part.strip()]


def is_gemma3_it(model_name):
    name = str(model_name).lower()
    return "gemma-3" in name and name.endswith("-it")


def resolve_ct_transcoder_set(model_name, width, l0, override=None):
    if override:
        return override
    name = model_name.lower()
    if "4b" in name:
        size = "4b"
    elif "1b" in name:
        size = "1b"
    elif "270m" in name:
        size = "270m"
    else:
        raise ValueError(f"Unsupported model for circuit-tracer mapping: {model_name}")
    variant = "it" if "it" in name else "pt"
    return f"mwhanna/gemma-scope-2-{size}-{variant}/transcoder_all/width_{width}_l0_{l0}_affine"


def load_circuit_tracer(ct_path=None):
    if ct_path:
        path = str(Path(ct_path).expanduser())
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        replacement_model = importlib.import_module(
            "circuit_tracer.replacement_model.replacement_model"
        )
        graph_mod = importlib.import_module("circuit_tracer.graph")
        targets_mod = importlib.import_module("circuit_tracer.attribution.targets")
        offload_mod = importlib.import_module("circuit_tracer.utils.disk_offload")
        attribute_mod = importlib.import_module("circuit_tracer.attribution.attribute")
    except ModuleNotFoundError as err:
        raise RuntimeError(
            "Vendored circuit_tracer package is not importable."
        ) from err
    return {
        "ReplacementModel": replacement_model.ReplacementModel,
        "Graph": graph_mod.Graph,
        "prune_graph": graph_mod.prune_graph,
        "compute_node_influence": graph_mod.compute_node_influence,
        "compute_edge_influence": graph_mod.compute_edge_influence,
        "AttributionTargets": targets_mod.AttributionTargets,
        "offload_modules": offload_mod.offload_modules,
        "attribute": attribute_mod.attribute,
    }


def load_trajectory_steps(traj_dir, strategy=None, max_samples=None):
    steps = []
    for path in sorted(Path(traj_dir).glob("*_step*.json")):
        with open(path) as f:
            rec = json.load(f)
        if strategy and rec["strategy"] != strategy:
            continue
        steps.append(rec)
        if max_samples and len(steps) >= max_samples:
            break
    return steps


def sample_representative_steps(steps, per_action, seed, include_invalid=False):
    groups = defaultdict(list)
    for step in steps:
        action = step["action_type"]
        if action not in VALID_ACTIONS and not include_invalid:
            continue
        groups[action].append(step)
    rng = random.Random(seed)
    sampled = []
    order = VALID_ACTIONS + sorted(k for k in groups if k not in VALID_ACTIONS)
    for action in order:
        items = groups.get(action, [])
        if not items:
            continue
        if per_action and len(items) > per_action:
            chosen = rng.sample(items, per_action)
        else:
            chosen = list(items)
        chosen.sort(key=lambda rec: (rec["task_id"], rec["step_idx"]))
        sampled.extend(chosen)
    sampled.sort(key=lambda rec: (rec["action_type"], rec["task_id"], rec["step_idx"]))
    return sampled


def trace_prompt(
    prompt,
    model,
    ct,
    attribution_targets,
    max_n_logits,
    desired_logit_prob,
    node_threshold,
    edge_threshold,
    offload,
    batch_size,
    max_seq_len,
    max_feature_nodes,
):
    """Trace attribution graph for a single prompt using circuit-tracer's high-level API."""
    # For Gemma-3 IT models, apply chat template to get proper token format
    if is_gemma3_it(model.cfg.model_name):
        # If we need to truncate, do it on text before applying chat template
        # to preserve the required prefix tokens
        if max_seq_len:
            # Estimate: truncate text to roughly fit, accounting for chat template overhead
            # Chat template adds ~10 tokens, so allow margin
            target_chars = max_seq_len * 3  # ~3 chars per token heuristic
            if len(prompt) > target_chars:
                prompt = prompt[-target_chars:]

        input_ids = model.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)

        # Final length check after tokenization
        if max_seq_len and input_ids.shape[-1] > max_seq_len:
            # Keep prefix (chat template) and truncate middle
            prefix_len = 4  # <bos><start_of_turn>user\n
            suffix_len = max_seq_len - prefix_len
            input_ids = torch.cat(
                [input_ids[..., :prefix_len], input_ids[..., -suffix_len:]], dim=-1
            )
    else:
        input_ids = model.ensure_tokenized(prompt)
        # Simple truncation for non-Gemma3 models
        if max_seq_len and input_ids.shape[-1] > max_seq_len:
            input_ids = input_ids[..., -max_seq_len:]

    # Use circuit-tracer's attribute() function with pre-tokenized input
    graph = ct["attribute"](
        prompt=input_ids,
        model=model,
        attribution_targets=attribution_targets,
        max_n_logits=max_n_logits,
        desired_logit_prob=desired_logit_prob,
        offload=offload,
        batch_size=batch_size,
        max_feature_nodes=max_feature_nodes,
        verbose=False,
    )

    if len(graph.selected_features) == 0:
        return None

    # Apply circuit-tracer's built-in pruning
    prune_result = ct["prune_graph"](
        graph, node_threshold=node_threshold, edge_threshold=edge_threshold
    )
    node_mask = prune_result.node_mask
    edge_mask = prune_result.edge_mask

    n_features = len(graph.selected_features)

    # Get pruned feature indices
    feature_mask = node_mask[:n_features]
    selected_features = torch.where(feature_mask)[0]

    if len(selected_features) == 0:
        return None

    # Build compact adjacency with only pruned nodes
    pruned_adj = graph.adjacency_matrix.clone()
    pruned_adj[~node_mask] = 0
    pruned_adj[:, ~node_mask] = 0
    pruned_adj[~edge_mask] = 0

    # Extract feature nodes (layer, position, feature_id)
    feature_nodes = graph.selected_features[selected_features].cpu()

    return (
        CompactTraceGraph(
            prompt=model.tokenizer.decode(graph.input_tokens),
            input_tokens=graph.input_tokens.detach().cpu(),
            feature_nodes=feature_nodes,
            logit_targets=[
                t.token_str or str(t.vocab_idx) for t in graph.logit_targets
            ],
            logit_weights=graph.logit_probabilities.detach().cpu(),
            adjacency_matrix=pruned_adj.cpu(),
        ),
        node_mask,
        edge_mask,
        graph,
    )


def aggregate_graph(
    graph, node_mask, edge_mask, raw_graph, ct, node_scores, edge_scores, logit_edges
):
    """Aggregate pruned graph statistics into global accumulators."""
    n_logits = len(raw_graph.logit_targets)
    n_features = len(raw_graph.selected_features)
    n_tokens = len(raw_graph.input_tokens)

    # Compute influences for scoring
    logit_weights = torch.zeros(raw_graph.adjacency_matrix.shape[0])
    logit_weights[-n_logits:] = raw_graph.logit_probabilities

    node_influence = ct["compute_node_influence"](
        raw_graph.adjacency_matrix, logit_weights
    )

    pruned_adj = raw_graph.adjacency_matrix.clone()
    pruned_adj[~node_mask] = 0
    pruned_adj[:, ~node_mask] = 0
    edge_influence = ct["compute_edge_influence"](pruned_adj, logit_weights)

    # Feature keys: (layer, feature_id) - active_features[selected_features] gives (layer, pos, feat)
    feat_nodes = raw_graph.active_features[raw_graph.selected_features].cpu()
    feat_keys = [(int(node[0].item()), int(node[2].item())) for node in feat_nodes]

    # Accumulate node scores
    for idx, key in enumerate(feat_keys):
        if not bool(node_mask[idx]):
            continue
        item = node_scores[key]
        item["score"] += float(node_influence[idx].item())
        item["count"] += 1

    # Accumulate feature-to-feature edge scores
    for dst in range(n_features):
        if not bool(node_mask[dst]):
            continue
        dst_key = feat_keys[dst]
        for src in range(n_features):
            if not bool(edge_mask[dst, src]):
                continue
            src_key = feat_keys[src]
            item = edge_scores[(src_key, dst_key)]
            item["score"] += float(edge_influence[dst, src].item())
            item["raw_sum"] += float(raw_graph.adjacency_matrix[dst, src].item())
            item["count"] += 1

    # Accumulate feature-to-logit edges
    first_logit = raw_graph.adjacency_matrix.shape[0] - n_logits
    for logit_idx, target in enumerate(raw_graph.logit_targets):
        target_str = target.token_str or str(target.vocab_idx)
        row = first_logit + logit_idx
        for src in range(n_features):
            if not bool(edge_mask[row, src]):
                continue
            src_key = feat_keys[src]
            item = logit_edges[(src_key, target_str)]
            item["score"] += float(edge_influence[row, src].item())
            item["raw_sum"] += float(raw_graph.adjacency_matrix[row, src].item())
            item["count"] += 1


def finalize_global_circuit(
    node_scores, edge_scores, logit_edges, top_nodes, top_edges, top_logit_edges
):
    """Build final global circuit from accumulated scores."""
    nodes = sorted(
        [
            {
                "layer": key[0],
                "feature_id": key[1],
                "score": item["score"],
                "count": item["count"],
                "mean_score": item["score"] / max(item["count"], 1),
            }
            for key, item in node_scores.items()
        ],
        key=lambda item: (-item["score"], item["layer"], item["feature_id"]),
    )[:top_nodes]

    keep = {(node["layer"], node["feature_id"]) for node in nodes}

    edges = sorted(
        [
            {
                "src_layer": src[0],
                "src_feature_id": src[1],
                "dst_layer": dst[0],
                "dst_feature_id": dst[1],
                "score": item["score"],
                "mean_score": item["score"] / max(item["count"], 1),
                "mean_raw": item["raw_sum"] / max(item["count"], 1),
                "count": item["count"],
            }
            for (src, dst), item in edge_scores.items()
            if src in keep and dst in keep
        ],
        key=lambda item: (
            -item["score"],
            item["src_layer"],
            item["src_feature_id"],
            item["dst_layer"],
            item["dst_feature_id"],
        ),
    )[:top_edges]

    output_edges = sorted(
        [
            {
                "src_layer": src[0],
                "src_feature_id": src[1],
                "target": target,
                "score": item["score"],
                "mean_score": item["score"] / max(item["count"], 1),
                "mean_raw": item["raw_sum"] / max(item["count"], 1),
                "count": item["count"],
            }
            for (src, target), item in logit_edges.items()
            if src in keep
        ],
        key=lambda item: (
            -item["score"],
            item["src_layer"],
            item["src_feature_id"],
            item["target"],
        ),
    )[:top_logit_edges]

    return {
        "nodes": nodes,
        "edges": edges,
        "output_edges": output_edges,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Circuit discovery via circuit-tracer attribution graphs"
    )
    parser.add_argument(
        "--trajectories", default="trajectories", help="Trajectory directory"
    )
    parser.add_argument(
        "--out",
        default=env_opt_path("CIRCUITS_OUT") or "results/circuits",
        help="Output directory",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Model name")
    parser.add_argument(
        "--device",
        default=env_str("MODEL_DEVICE", "auto"),
        help="Device: auto, cpu, cuda, or cuda:N",
    )
    parser.add_argument(
        "--strategy",
        default=None,
        choices=["react", "act_only"],
        help="Optional strategy filter",
    )
    parser.add_argument(
        "--width",
        default=env_str("TRANSCODER_WIDTH", env_str("WIDTH", "16k")),
        choices=["16k", "262k"],
        help="Transcoder width",
    )
    parser.add_argument(
        "--l0",
        default=env_str("TRANSCODER_L0", env_str("L0", "big")),
        choices=["big", "small"],
        help="Transcoder L0 variant",
    )
    parser.add_argument(
        "--samples-per-action",
        type=int,
        default=env_int("CIRCUIT_SAMPLES_PER_ACTION", 50),
        help="Representative steps per action type",
    )
    parser.add_argument(
        "--action-targets",
        default=env_str("CIRCUIT_ACTION_TARGETS", "think,search,click"),
        help="Comma-separated action logits to trace",
    )
    parser.add_argument(
        "--node-threshold",
        type=float,
        default=env_float("CIRCUIT_NODE_THRESHOLD", 0.8),
        help="Node pruning threshold (fraction of influence to keep)",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=env_float("CIRCUIT_EDGE_THRESHOLD", 0.98),
        help="Edge pruning threshold (fraction of influence to keep)",
    )
    parser.add_argument(
        "--global-top-nodes",
        type=int,
        default=env_int("CIRCUIT_GLOBAL_TOP_NODES", 200),
        help="Nodes kept in the global circuit",
    )
    parser.add_argument(
        "--global-top-edges",
        type=int,
        default=env_int("CIRCUIT_GLOBAL_TOP_EDGES", 500),
        help="Feature-to-feature edges kept in the global circuit",
    )
    parser.add_argument(
        "--global-top-output-edges",
        type=int,
        default=env_int("CIRCUIT_GLOBAL_TOP_OUTPUT_EDGES", 200),
        help="Feature-to-logit edges kept in the global circuit",
    )
    parser.add_argument(
        "--trace-offload",
        default=env_str("CIRCUIT_TRACE_OFFLOAD", "none"),
        choices=["none", "cpu", "disk"],
        help="Offload mode for circuit-tracer",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=env_int("CIRCUIT_BATCH_SIZE", 64),
        help="Batch size for attribution (lower = less VRAM)",
    )
    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=env_opt_int("CIRCUIT_MAX_SEQ_LEN"),
        help="Max sequence length (truncates from start, keeps end)",
    )
    parser.add_argument(
        "--max-feature-nodes",
        type=int,
        default=env_int("CIRCUIT_MAX_FEATURE_NODES", 10000),
        help="Max feature nodes per graph (limits memory)",
    )
    parser.add_argument(
        "--circuit-tracer-path",
        default=env_opt_path("CIRCUIT_TRACER_PATH"),
        help="Path to a local circuit-tracer clone",
    )
    parser.add_argument(
        "--ct-transcoder-set",
        default=env_opt_path("CIRCUIT_TRACER_TRANSCODERS"),
        help="Optional explicit circuit-tracer transcoder set",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=env_opt_int("MAX_SAMPLES"),
        help="Optional cap before representative sampling",
    )
    parser.add_argument(
        "--seed", type=int, default=env_int("SEED", 42), help="Random seed"
    )
    parser.add_argument(
        "--save-graphs", action="store_true", help="Save per-prompt graph .pt files"
    )
    parser.add_argument("--tag", default=None, help="Optional output tag override")
    args = parser.parse_args()

    action_targets = parse_csv(args.action_targets)
    steps = load_trajectory_steps(args.trajectories, args.strategy, args.max_samples)
    if not steps:
        raise RuntimeError("No trajectory steps matched the requested filters")

    rep_steps = sample_representative_steps(steps, args.samples_per_action, args.seed)
    if not rep_steps:
        raise RuntimeError(
            "Representative sampling found no valid think/search/click steps"
        )
    rep_counts = Counter(step["action_type"] for step in rep_steps)
    print(
        f"[SAMPLE] selected={len(rep_steps)} per_action={dict(rep_counts)}", flush=True
    )

    # Load circuit-tracer replacement model directly (no act-grad prefiltering)
    ct = load_circuit_tracer(args.circuit_tracer_path)

    # Get model name for transcoder resolution
    model_name, _, _ = load_model_and_tokenizer(args.model, "cpu")
    del _
    cleanup_memory()

    ct_transcoder_set = resolve_ct_transcoder_set(
        model_name, args.width, args.l0, args.ct_transcoder_set
    )

    # Resolve device before passing to circuit-tracer (safetensors doesn't accept "auto")
    resolved_device = resolve_model_device(args.device)
    print(
        f"[TRACE] Loading circuit-tracer model with {ct_transcoder_set}...", flush=True
    )
    ct_model = ct["ReplacementModel"].from_pretrained(
        model_name,
        ct_transcoder_set,
        backend="nnsight",
        device=resolved_device,
        dtype=model_load_dtype(),
    )
    device = ct_model.device

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = out_dir / "graphs"
    if args.save_graphs:
        graphs_dir.mkdir(parents=True, exist_ok=True)

    node_scores = defaultdict(lambda: {"score": 0.0, "count": 0})
    edge_scores = defaultdict(lambda: {"score": 0.0, "raw_sum": 0.0, "count": 0})
    logit_edges = defaultdict(lambda: {"score": 0.0, "raw_sum": 0.0, "count": 0})
    prompt_summaries = []
    traced = 0
    skipped = 0
    offload = None if args.trace_offload == "none" else args.trace_offload

    for idx, step in enumerate(rep_steps, start=1):
        result = trace_prompt(
            step["full_prompt"],
            ct_model,
            ct,
            action_targets,
            max_n_logits=len(action_targets),
            desired_logit_prob=1.0,
            node_threshold=args.node_threshold,
            edge_threshold=args.edge_threshold,
            offload=offload,
            batch_size=args.batch_size,
            max_seq_len=args.max_seq_len,
            max_feature_nodes=args.max_feature_nodes,
        )
        if result is None:
            skipped += 1
            print(f"  [{idx}/{len(rep_steps)}] skipped (no features)", flush=True)
            continue

        graph, node_mask, edge_mask, raw_graph = result
        traced += 1

        aggregate_graph(
            graph,
            node_mask,
            edge_mask,
            raw_graph,
            ct,
            node_scores,
            edge_scores,
            logit_edges,
        )
        prompt_summaries.append(
            {
                "task_id": step["task_id"],
                "step_idx": step["step_idx"],
                "strategy": step["strategy"],
                "action_type": step["action_type"],
                "n_feature_nodes": int(len(graph.feature_nodes)),
                "n_logits": int(len(graph.logit_targets)),
            }
        )
        if args.save_graphs:
            graph.to_pt(
                graphs_dir
                / f"{step['task_id']}_{step['strategy']}_step{step['step_idx']}.pt"
            )
        print(
            f"  [{idx}/{len(rep_steps)}] traced {step['action_type']} "
            f"({len(graph.feature_nodes)} features)",
            flush=True,
        )

    if traced == 0:
        raise RuntimeError("No prompts were successfully traced")

    global_circuit = finalize_global_circuit(
        node_scores,
        edge_scores,
        logit_edges,
        args.global_top_nodes,
        args.global_top_edges,
        args.global_top_output_edges,
    )

    # Compute mean_abs for steering from output edges
    # (For each feature, average the absolute raw edge weight to logits)
    feature_abs_sums = defaultdict(lambda: {"sum": 0.0, "count": 0})
    for (src, _), item in logit_edges.items():
        if item["count"] > 0:
            feature_abs_sums[src]["sum"] += abs(item["raw_sum"])
            feature_abs_sums[src]["count"] += item["count"]

    for node in global_circuit["nodes"]:
        key = (node["layer"], node["feature_id"])
        stats = feature_abs_sums.get(key, {"sum": 0.0, "count": 1})
        node["mean_abs"] = stats["sum"] / max(stats["count"], 1)

    tag = args.tag or args.strategy or "all"
    stem = f"circuit_{tag}_{args.width}"
    result = {
        "model": model_name,
        "device": str(device),
        "strategy": args.strategy,
        "trajectories_path": str(args.trajectories),
        "circuit_tracer_path": str(args.circuit_tracer_path)
        if args.circuit_tracer_path
        else None,
        "circuit_tracer_transcoders": ct_transcoder_set,
        "width": args.width,
        "l0": args.l0,
        "action_targets": action_targets,
        "samples_per_action": args.samples_per_action,
        "node_threshold": args.node_threshold,
        "edge_threshold": args.edge_threshold,
        "n_loaded_steps": len(steps),
        "n_representative_steps": len(rep_steps),
        "n_traced_prompts": traced,
        "n_skipped_prompts": skipped,
        "representative_action_counts": dict(rep_counts),
        "prompt_summaries": prompt_summaries,
        "global_circuit": global_circuit,
    }
    atomic_torch_save(result, out_dir / f"{stem}.pt")
    atomic_json_dump(result, out_dir / f"{stem}.json", indent=2)
    cleanup_memory()
    print(f"[DONE] Saved {out_dir / f'{stem}.json'}", flush=True)


if __name__ == "__main__":
    main()
