"""Representative-step circuit tracing for WebShop action selection.

Pipeline:
1. Load saved trajectory steps.
2. Sample a representative subset per action type.
3. Score latents globally with activation x gradient and keep the top-N.
4. Trace prompt-level attribution graphs using the circuit-tracer nnsight method,
   restricted to the screened latents.
5. Aggregate prompt-level nodes and edges into a global circuit.
"""

import argparse
from dataclasses import dataclass
import importlib
import json
import sys
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import cast

import torch

from config import env_float, env_int, env_opt_int, env_opt_path, env_str
from utils import (
    DEFAULT_MODEL,
    atomic_json_dump,
    atomic_torch_save,
    build_inputs,
    cleanup_memory,
    encode_text,
    get_model_device,
    get_model_layers,
    get_num_layers,
    load_model_and_tokenizer,
    model_load_dtype,
)

VALID_ACTIONS = ["think", "search", "click"]

TRANSCODER_RELEASES = {
    "gemma1b": "gemma-scope-2-1b-it-transcoders-all",
    "gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "google/gemma-3-1b-it": "gemma-scope-2-1b-it-transcoders-all",
    "gemma4b": "gemma-scope-2-4b-it-transcoders-all",
    "gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
    "google/gemma-3-4b-it": "gemma-scope-2-4b-it-transcoders-all",
}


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


def prepare_prompt_inputs(tokenizer, prompt, model_name, device):
    if is_gemma3_it(model_name) and hasattr(tokenizer, "apply_chat_template"):
        input_ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        )
        input_ids = input_ids.to(device)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids, device=device),
        }
    return build_inputs(tokenizer, prompt, device)


def get_transcoder_release(model_name):
    for key, release in TRANSCODER_RELEASES.items():
        if key in model_name.lower():
            return release
    raise ValueError(f"No transcoder release found for model: {model_name}")


def load_sae_transcoders(release, layers, width, l0, device):
    sae_mod = importlib.import_module("sae_lens")
    sae_cls = sae_mod.SAE
    transcoders = {}
    for layer in layers:
        sae_id = f"layer_{layer}_width_{width}_l0_{l0}"
        sae = sae_cls.from_pretrained(release=release, sae_id=sae_id, device="cpu")
        sae = sae.to(device)
        sae.eval()
        transcoders[layer] = sae
    return transcoders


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


def action_token_ids(tokenizer, action_targets):
    return {
        action: encode_text(tokenizer, action, add_special_tokens=False)[0]
        for action in action_targets
    }


def action_margin(logits_last, action_type, token_ids):
    logits = {name: logits_last[idx] for name, idx in token_ids.items()}
    if action_type in logits and len(logits) > 1:
        chosen = logits[action_type]
        others = torch.stack(
            [val for name, val in logits.items() if name != action_type]
        )
        return chosen - others.mean()
    return -torch.stack(list(logits.values())).max()


def actgrad_prefilter(
    steps, model, tokenizer, transcoders, device, action_targets, model_name
):
    token_ids = action_token_ids(tokenizer, action_targets)
    layers_module = get_model_layers(model)
    score_sum = defaultdict(float)
    counts = defaultdict(int)
    act_sum = defaultdict(float)

    for step in steps:
        inputs = prepare_prompt_inputs(
            tokenizer, step["full_prompt"], model_name, device
        )
        z_store = {}
        handles = []

        for layer, transcoder in transcoders.items():

            def make_hook(layer_idx, tc):
                def hook(module, module_inputs, output):
                    hidden = module_inputs[0][:, -1, :]
                    z = tc.encode(hidden)
                    z.retain_grad()
                    z_store[layer_idx] = z
                    recon = tc.decode(z)
                    if isinstance(output, tuple):
                        mod = output[0].clone()
                        mod[:, -1, :] = recon.to(device=mod.device, dtype=mod.dtype)
                        return (mod,) + output[1:]
                    mod = output.clone()
                    mod[:, -1, :] = recon.to(device=mod.device, dtype=mod.dtype)
                    return mod

                return hook

            handles.append(
                layers_module[layer].mlp.register_forward_hook(
                    make_hook(layer, transcoder)
                )
            )

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            outputs = model(**inputs)
            scalar = action_margin(
                outputs.logits[0, -1, :], step["action_type"], token_ids
            )
        scalar.backward()

        for layer, z in z_store.items():
            grad = z.grad.squeeze(0)
            acts = z.detach().squeeze(0)
            active = (acts > 0).nonzero(as_tuple=True)[0]
            for idx in active.tolist():
                key = (layer, idx)
                val = abs(acts[idx].item()) * abs(grad[idx].item())
                score_sum[key] += val
                counts[key] += 1
                act_sum[key] += abs(acts[idx].item())

        for handle in handles:
            handle.remove()
        model.zero_grad(set_to_none=True)

    n = max(len(steps), 1)
    ranked = []
    for key, score in score_sum.items():
        ranked.append(
            {
                "layer": key[0],
                "feature_id": key[1],
                "score": score / n,
                "count": counts[key],
                "freq": counts[key] / n,
                "mean_abs": act_sum[key] / n,
            }
        )
    ranked.sort(
        key=lambda item: (
            -item["score"],
            -item["freq"],
            item["layer"],
            item["feature_id"],
        )
    )
    return ranked


def resolve_ct_transcoder_set(model_name, width, l0, override=None):
    if override:
        return override
    name = model_name.lower()
    if "4b" in name:
        size = "4b"
    elif "1b" in name:
        size = "1b"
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
    except ModuleNotFoundError as err:
        raise RuntimeError(
            "Vendored circuit_tracer package is not importable."
        ) from err
    return {
        "ReplacementModel": replacement_model.ReplacementModel,
        "compute_node_influence": graph_mod.compute_node_influence,
        "compute_edge_influence": graph_mod.compute_edge_influence,
        "compute_partial_influences": graph_mod.compute_partial_influences,
        "AttributionTargets": targets_mod.AttributionTargets,
        "offload_modules": offload_mod.offload_modules,
    }


def prune_compact_graph(graph, ct, node_threshold, edge_threshold):
    n_logits = len(graph.logit_targets)
    n_features = len(graph.feature_nodes)
    logit_weights = torch.zeros(graph.adjacency_matrix.shape[0], dtype=torch.float32)
    logit_weights[-n_logits:] = graph.logit_weights.float()

    node_influence = ct["compute_node_influence"](graph.adjacency_matrix, logit_weights)
    node_mask = node_influence >= graph.adjacency_matrix.new_tensor(0)
    if node_threshold < 1.0:
        scores = node_influence.clone()
        thresh = torch.sort(scores, descending=True).values
        thresh = thresh[0] if len(thresh) else graph.adjacency_matrix.new_tensor(0)
        if len(scores):
            total = scores.sum().clamp(min=1e-10)
            sorted_scores = torch.sort(scores, descending=True).values
            cumulative = torch.cumsum(sorted_scores, dim=0) / total
            idx = int(torch.searchsorted(cumulative, node_threshold).item())
            idx = min(idx, len(sorted_scores) - 1)
            thresh = sorted_scores[idx]
        node_mask = node_influence >= thresh
    node_mask[-n_logits:] = True

    pruned = graph.adjacency_matrix.clone()
    pruned[~node_mask] = 0
    pruned[:, ~node_mask] = 0

    edge_influence = ct["compute_edge_influence"](pruned, logit_weights)
    flat = edge_influence.flatten()
    thresh = (
        torch.sort(flat, descending=True).values[-1]
        if len(flat)
        else pruned.new_tensor(0)
    )
    if len(flat):
        total = flat.sum().clamp(min=1e-10)
        sorted_scores = torch.sort(flat, descending=True).values
        cumulative = torch.cumsum(sorted_scores, dim=0) / total
        idx = int(torch.searchsorted(cumulative, edge_threshold).item())
        idx = min(idx, len(sorted_scores) - 1)
        thresh = sorted_scores[idx]
    edge_mask = edge_influence >= thresh

    old_node_mask = node_mask.clone()
    node_mask[:n_features] &= edge_mask[:, :n_features].any(0)
    while not torch.all(node_mask == old_node_mask):
        old_node_mask[:] = node_mask
        edge_mask[~node_mask] = False
        edge_mask[:, ~node_mask] = False
        node_mask[:n_features] &= edge_mask[:, :n_features].any(0)

    return node_mask, edge_mask, node_influence, edge_influence


def attribute_allowed_features(
    prompt,
    model,
    ct,
    allowed_features,
    attribution_targets,
    max_n_logits,
    desired_logit_prob,
    batch_size,
    max_feature_nodes,
    offload,
    update_interval,
):
    if is_gemma3_it(model.cfg.model_name):
        input_ids = model.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
        ).to(model.device)
    else:
        input_ids = model.ensure_tokenized(prompt)
    ctx = model.setup_attribution(input_ids, allowed_features=allowed_features)
    activation_matrix = ctx.activation_matrix.coalesce()
    all_indices = activation_matrix.indices()
    if activation_matrix._nnz() == 0:
        return None

    feat_layers = all_indices[0]
    feat_pos = all_indices[1]
    encoder_vecs = ctx.encoder_vecs
    total_allowed_feats = activation_matrix._nnz()
    n_layers, n_pos, _ = activation_matrix.shape

    offload_handles = []
    try:
        if offload and not model.skip_transcoder:
            offload_handles += ct["offload_modules"](model.transcoders, offload)

        with model.trace() as tracer:
            with tracer.invoke(input_ids.expand(batch_size, -1)):
                pass
            detach_barrier = tracer.barrier(2)
            model.configure_gradient_flow(tracer)
            model.configure_skip_connection(tracer, barrier=detach_barrier)
            ctx.cache_residual(model, tracer, barrier=detach_barrier)

        if offload:
            offload_handles += ct["offload_modules"](
                [layer.mlp for layer in getattr(model.pre_logit_location, "layers")],
                offload,
            )
            if model.skip_transcoder:
                offload_handles += ct["offload_modules"](model.transcoders, offload)

        targets = ct["AttributionTargets"](
            attribution_targets=attribution_targets,
            logits=ctx.logits[0, -1],
            unembed_proj=cast(torch.Tensor, model.unembed_weight),
            tokenizer=model.tokenizer,
            max_n_logits=max_n_logits,
            desired_logit_prob=desired_logit_prob,
        )

        if offload:
            offload_handles += ct["offload_modules"]([model.embed_location], offload)
            tied = (
                model.embed_weight.untyped_storage().data_ptr()
                == model.unembed_weight.untyped_storage().data_ptr()
            )
            if not tied:
                offload_handles += ct["offload_modules"]([model.lm_head], offload)

        actual_max = min(max_feature_nodes or total_allowed_feats, total_allowed_feats)
        n_logits = len(targets)
        total_nodes = total_allowed_feats + n_logits

        edge_matrix = torch.zeros(actual_max + n_logits, total_nodes)
        row_to_node_index = torch.zeros(actual_max + n_logits, dtype=torch.int32)

        for start in range(0, n_logits, batch_size):
            batch = targets.logit_vectors[start : start + batch_size]
            rows = ctx.compute_feature_batch(
                layers=torch.full((batch.shape[0],), n_layers),
                positions=torch.full((batch.shape[0],), n_pos - 1),
                inject_values=batch,
            )
            end = start + batch.shape[0]
            edge_matrix[start:end, :total_allowed_feats] = rows.cpu()
            row_to_node_index[start:end] = (
                torch.arange(start, end) + total_allowed_feats
            )

        st = n_logits
        visited = torch.zeros(total_allowed_feats, dtype=torch.bool)
        n_visited = 0
        while n_visited < actual_max:
            if actual_max == total_allowed_feats:
                pending = torch.arange(total_allowed_feats)
            else:
                influences = ct["compute_partial_influences"](
                    edge_matrix[:st],
                    targets.logit_probabilities,
                    row_to_node_index[:st],
                )
                feature_rank = torch.argsort(
                    influences[:total_allowed_feats], descending=True
                ).cpu()
                queue_size = min(update_interval * batch_size, actual_max - n_visited)
                pending = feature_rank[~visited[feature_rank]][:queue_size]

            for idx_batch in [
                pending[i : i + batch_size] for i in range(0, len(pending), batch_size)
            ]:
                n_visited += len(idx_batch)
                rows = ctx.compute_feature_batch(
                    layers=feat_layers[idx_batch],
                    positions=feat_pos[idx_batch],
                    inject_values=encoder_vecs[idx_batch],
                    retain_graph=n_visited < actual_max,
                )
                end = st + rows.shape[0]
                edge_matrix[st:end, :total_allowed_feats] = rows.cpu()
                row_to_node_index[st:end] = idx_batch
                visited[idx_batch] = True
                st = end

        selected_allowed = torch.where(visited)[0]
        if actual_max < total_allowed_feats:
            non_feature_nodes = torch.arange(total_allowed_feats, total_nodes)
            col_read = torch.cat([selected_allowed, non_feature_nodes])
            edge_matrix = edge_matrix[:, col_read]
        else:
            col_read = torch.arange(total_nodes)

        row_sorted = row_to_node_index.argsort()
        adjacency_matrix = edge_matrix[row_sorted].detach()
        feature_nodes = all_indices[:, selected_allowed].T.cpu()
        logit_targets_out = [
            target.token_str or str(target.vocab_idx)
            for target in targets.logit_targets
        ]

        return CompactTraceGraph(
            prompt=model.tokenizer.decode(input_ids.squeeze(0)),
            input_tokens=input_ids.squeeze(0).detach().cpu(),
            feature_nodes=feature_nodes,
            logit_targets=logit_targets_out,
            logit_weights=targets.logit_probabilities.detach().cpu(),
            adjacency_matrix=adjacency_matrix.cpu(),
        )
    finally:
        for handle in offload_handles:
            handle()


def aggregate_graph(
    graph, ct, node_threshold, edge_threshold, node_scores, edge_scores, logit_edges
):
    node_mask, edge_mask, node_influence, edge_influence = prune_compact_graph(
        graph, ct, node_threshold, edge_threshold
    )
    n_logits = len(graph.logit_targets)
    n_features = len(graph.feature_nodes)
    feat_nodes = graph.feature_nodes.cpu()
    feat_keys = [(int(node[0].item()), int(node[2].item())) for node in feat_nodes]

    for idx, key in enumerate(feat_keys):
        if not bool(node_mask[idx]):
            continue
        item = node_scores[key]
        item["score"] += float(node_influence[idx].item())
        item["count"] += 1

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
            item["raw_sum"] += float(graph.adjacency_matrix[dst, src].item())
            item["count"] += 1

    first_logit = graph.adjacency_matrix.shape[0] - n_logits
    for logit_idx, target in enumerate(graph.logit_targets):
        row = first_logit + logit_idx
        for src in range(n_features):
            if not bool(edge_mask[row, src]):
                continue
            src_key = feat_keys[src]
            item = logit_edges[(src_key, target)]
            item["score"] += float(edge_influence[row, src].item())
            item["raw_sum"] += float(graph.adjacency_matrix[row, src].item())
            item["count"] += 1


def finalize_global_circuit(
    node_scores, edge_scores, logit_edges, top_nodes, top_edges, top_logit_edges
):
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
    parser = argparse.ArgumentParser()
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
        "--layers",
        default=None,
        help="Optional comma-separated layer filter for screening",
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
        default=env_int("CIRCUIT_SAMPLES_PER_ACTION", 1000),
        help="Representative steps per action",
    )
    parser.add_argument(
        "--prefilter-top-n",
        type=int,
        default=env_int("CIRCUIT_PREFILTER_TOP_N", 1000),
        help="Latents kept after act×grad screening",
    )
    parser.add_argument(
        "--action-targets",
        default=env_str("CIRCUIT_ACTION_TARGETS", "think,search,click"),
        help="Comma-separated action logits to trace",
    )
    parser.add_argument(
        "--trace-batch-size",
        type=int,
        default=env_int("CIRCUIT_TRACE_BATCH_SIZE", 128),
        help="Batch size for circuit-tracer backward passes",
    )
    parser.add_argument(
        "--trace-update-interval",
        type=int,
        default=env_int("CIRCUIT_TRACE_UPDATE_INTERVAL", 4),
        help="Feature rank refresh interval for circuit-tracer",
    )
    parser.add_argument(
        "--max-feature-nodes",
        type=int,
        default=env_opt_int("CIRCUIT_MAX_FEATURE_NODES"),
        help="Optional cap on active allowed feature nodes per prompt",
    )
    parser.add_argument(
        "--node-threshold",
        type=float,
        default=env_float("CIRCUIT_NODE_THRESHOLD", 0.8),
        help="Per-graph node pruning threshold",
    )
    parser.add_argument(
        "--edge-threshold",
        type=float,
        default=env_float("CIRCUIT_EDGE_THRESHOLD", 0.98),
        help="Per-graph edge pruning threshold",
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
    layers = parse_layers(args.layers)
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

    print(f"[PREFILTER] Loading {args.model} on {args.device}...", flush=True)
    model_name, tokenizer, model = load_model_and_tokenizer(args.model, args.device)
    device = get_model_device(model)
    if layers is None:
        layers = list(range(get_num_layers(model)))
    release = get_transcoder_release(model_name)
    transcoders = load_sae_transcoders(release, layers, args.width, args.l0, device)
    ranked = actgrad_prefilter(
        rep_steps, model, tokenizer, transcoders, device, action_targets, model_name
    )
    if not ranked:
        raise RuntimeError("Gradient screening found no active latents")
    top_latents = ranked[: args.prefilter_top_n]
    allowed = {(item["layer"], item["feature_id"]) for item in top_latents}
    print(f"[PREFILTER] kept={len(top_latents)} latents", flush=True)

    del model, tokenizer, transcoders
    cleanup_memory()

    ct = load_circuit_tracer(args.circuit_tracer_path)
    ct_transcoder_set = resolve_ct_transcoder_set(
        model_name, args.width, args.l0, args.ct_transcoder_set
    )
    print(
        f"[TRACE] Loading circuit-tracer model with {ct_transcoder_set}...", flush=True
    )
    ct_model = ct["ReplacementModel"].from_pretrained(
        model_name,
        ct_transcoder_set,
        backend="nnsight",
        device=device,
        dtype=model_load_dtype(),
    )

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
        graph = attribute_allowed_features(
            step["full_prompt"],
            ct_model,
            ct,
            allowed,
            action_targets,
            max_n_logits=len(action_targets),
            desired_logit_prob=1.0,
            batch_size=args.trace_batch_size,
            max_feature_nodes=args.max_feature_nodes or len(allowed),
            offload=offload,
            update_interval=args.trace_update_interval,
        )
        if graph is None:
            skipped += 1
            continue
        traced += 1
        aggregate_graph(
            graph,
            ct,
            args.node_threshold,
            args.edge_threshold,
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
            f"  [{idx}/{len(rep_steps)}] traced {step['action_type']} step", flush=True
        )

    global_circuit = finalize_global_circuit(
        node_scores,
        edge_scores,
        logit_edges,
        args.global_top_nodes,
        args.global_top_edges,
        args.global_top_output_edges,
    )

    tag = args.tag or args.strategy or "all"
    stem = f"circuit_trace_{tag}_{args.width}"
    result = {
        "model": model_name,
        "device": str(device),
        "strategy": args.strategy,
        "trajectories_path": str(args.trajectories),
        "circuit_tracer_path": str(args.circuit_tracer_path)
        if args.circuit_tracer_path
        else None,
        "circuit_tracer_transcoders": ct_transcoder_set,
        "layers": layers,
        "width": args.width,
        "l0": args.l0,
        "action_targets": action_targets,
        "samples_per_action": args.samples_per_action,
        "prefilter_top_n": args.prefilter_top_n,
        "node_threshold": args.node_threshold,
        "edge_threshold": args.edge_threshold,
        "n_loaded_steps": len(steps),
        "n_representative_steps": len(rep_steps),
        "n_traced_prompts": traced,
        "n_skipped_prompts": skipped,
        "representative_action_counts": dict(rep_counts),
        "top_latents": top_latents,
        "prompt_summaries": prompt_summaries,
        "global_circuit": global_circuit,
    }
    atomic_torch_save(result, out_dir / f"{stem}.pt")
    atomic_json_dump(result, out_dir / f"{stem}.json", indent=2)
    cleanup_memory()
    print(f"[DONE] Saved {out_dir / f'{stem}.json'}", flush=True)


if __name__ == "__main__":
    main()
