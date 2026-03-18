"""Sparse feature circuit discovery via attribution patching.

Implements zero-ablation attribution patching (Marks et al., ICLR 2025) to
recover a sparse feature subgraph over GemmaScope SAE layers that causally
explains the ReAct think/act branch decision.

Three phases:
  Phase 1 — Node IE: Zero-ablation indirect effect per SAE feature per layer.
    IE_i = grad_z_i(m) * z_i
  Phase 2 — Edge IE: Cross-layer Jacobian-based feature-to-feature attribution.
    edge(f_i^La, f_j^Lb) = dz_b_j/dz_a_i * z_a_i
  Phase 3 — Subgraph Validation: Necessity and sufficiency tests on the
    recovered circuit using cached hidden states.

Metric: m = logP(think) - max(logP(search), logP(click))

Usage:
  python sparse_feature_circuits.py --phase "$CIRCUIT_PHASE"
  python sparse_feature_circuits.py --layers 17
  python sparse_feature_circuits.py --node-results "$NODE_RESULTS"
  python sparse_feature_circuits.py --test-gradient
"""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from config import (
    env_float,
    env_int,
    env_int_list,
    env_opt_int,
    env_opt_path,
    env_str,
)
from sae import jumprelu_encode, load_sae, sae_decode
from utils import (
    DEFAULT_MODEL,
    atomic_json_dump,
    atomic_torch_save,
    build_inputs,
    cleanup_memory,
    encode_text,
    get_model_layers,
    load_model_and_tokenizer,
)


def get_decision_token_ids(tokenizer):
    think_id = encode_text(tokenizer, "think", add_special_tokens=False)[0]
    search_id = encode_text(tokenizer, "search", add_special_tokens=False)[0]
    click_id = encode_text(tokenizer, "click", add_special_tokens=False)[0]
    return think_id, search_id, click_id


def load_data(data_path, max_samples=None):
    if os.path.isfile(data_path):
        ds = torch.load(data_path, weights_only=False)
        records = ds["records"][:max_samples] if max_samples else ds["records"]
        return [
            {
                "prompt": r["prompt"],
                "binary_label": r["binary_label"],
                "action": r.get("action", ""),
                "step": r.get("step", 0),
                "page_type": r.get("page_type"),
                "session_id": r.get("session_id")
                or r.get("session_state", {}).get("session")
                or f"sample_{i}",
                "idx": i,
            }
            for i, r in enumerate(records)
        ]
    files = sorted(f for f in os.listdir(data_path) if f.endswith(".pt"))
    if max_samples:
        files = files[:max_samples]
    out = []
    for i, f in enumerate(files):
        rec = torch.load(os.path.join(data_path, f), weights_only=False)
        rec["idx"] = i
        rec["session_id"] = (
            rec.get("session_id")
            or rec.get("session_state", {}).get("session")
            or f.split("_step")[0]
        )
        out.append(rec)
    return out


def load_all_saes(layers, width, l0, cache_dir):
    saes = {}
    for layer in layers:
        w, cfg = load_sae(layer, width, l0, cache_dir)
        if w is None:
            print(f"  [WARN] No SAE at layer {layer}, width {width}")
            continue
        saes[layer] = {k: v.float().cpu() for k, v in w.items()}
        print(f"  L{layer}: {saes[layer]['w_enc'].shape[1]} latents")
    return saes


# ── Metric computation from logits ───────────────────────────────────
def compute_metric(logits_last, think_id, act_ids):
    """m = logP(think) - max(logP(search), logP(click))"""
    lp = F.log_softmax(logits_last.float(), dim=-1)
    think_lp = lp[think_id]
    act_lp = torch.stack([lp[t] for t in act_ids]).max()
    return think_lp - act_lp


def checkpoint_path(out_dir, stem):
    return os.path.join(out_dir, f"{stem}.checkpoint.pt")


def maybe_save_checkpoint(args, stem, state, idx, total):
    if args.checkpoint_every <= 0:
        return
    if idx + 1 < total and (idx + 1) % args.checkpoint_every != 0:
        return
    atomic_torch_save(state, checkpoint_path(args.out_dir, stem))


def load_checkpoint(out_dir, stem):
    path = checkpoint_path(out_dir, stem)
    if not os.path.exists(path):
        return None
    print(f"[RESUME] {path}")
    return torch.load(path, weights_only=False)


def clear_checkpoint(out_dir, stem):
    path = checkpoint_path(out_dir, stem)
    if os.path.exists(path):
        os.remove(path)


# ══════════════════════════════════════════════════════════════════════
# Phase 1: Node IE
# ══════════════════════════════════════════════════════════════════════


def compute_node_ie_single(model, saes, prompt, tokenizer, think_id, act_ids, device):
    """Node IE at all SAE layers for one example.

    One forward pass captures hidden states, then one forward+backward per layer
    with SAE reconstruction injected to compute IE.
    """
    inputs = build_inputs(tokenizer, prompt, device)
    captured = {}

    # Capture hidden states at all SAE layers
    handles = []
    for li in saes:

        def _capture_hook(layer_idx):
            def hook(module, inp, out):
                h = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                captured[layer_idx] = h.detach().float().cpu()

            return hook

        handles.append(
            get_model_layers(model)[li].register_forward_hook(_capture_hook(li))
        )

    with torch.no_grad():
        model(**inputs, output_hidden_states=False)
    for h in handles:
        h.remove()
    results = {}
    for li, sae_w in saes.items():
        model.zero_grad(set_to_none=True)
        h = captured[li]
        z = jumprelu_encode(h, sae_w).detach()
        z_diff = z.clone().requires_grad_(True)
        h_hat = z_diff @ sae_w["w_dec"] + sae_w["b_dec"]

        # Inject SAE reconstruction at this layer
        def make_hook(h_hat_ref):
            def hook(module, inp, out):
                dtype = out[0].dtype if isinstance(out, tuple) else out.dtype
                h_gpu = h_hat_ref.to(device=device, dtype=dtype)
                if isinstance(out, tuple):
                    mod = out[0].clone()
                    mod[:, -1, :] = h_gpu
                    return (mod,) + out[1:]
                mod = out.clone()
                mod[:, -1, :] = h_gpu
                return mod

            return hook

        handle = get_model_layers(model)[li].register_forward_hook(make_hook(h_hat))
        with torch.enable_grad():
            outputs = model(**inputs, output_hidden_states=False, logits_to_keep=1)
        handle.remove()

        metric = compute_metric(outputs.logits[0, -1, :], think_id, act_ids)
        metric.backward()

        ie = z_diff.grad.detach().squeeze(0) * z.squeeze(0)
        results[li] = (ie, z.squeeze(0), metric.item())

        model.zero_grad(set_to_none=True)
        del outputs, metric, h_hat, z_diff

    return results


def run_node_phase(args, model, tokenizer, saes, samples, think_id, act_ids, device):
    n_latents = {l: saes[l]["w_enc"].shape[1] for l in saes}
    ie_sum = {l: torch.zeros(n) for l, n in n_latents.items()}
    ie_abs_sum = {l: torch.zeros(n) for l, n in n_latents.items()}
    ie_think_sum = {l: torch.zeros(n) for l, n in n_latents.items()}
    ie_act_sum = {l: torch.zeros(n) for l, n in n_latents.items()}
    z_sum = {l: torch.zeros(n) for l, n in n_latents.items()}
    metrics = {l: [] for l in saes}
    n_proc, n_think, n_act = 0, 0, 0
    start_idx = 0
    ckpt = load_checkpoint(args.out_dir, f"nodes_{args.width}")
    if ckpt is not None:
        ie_sum = ckpt["ie_sum"]
        ie_abs_sum = ckpt["ie_abs_sum"]
        ie_think_sum = ckpt["ie_think_sum"]
        ie_act_sum = ckpt["ie_act_sum"]
        z_sum = ckpt["z_sum"]
        metrics = ckpt["metrics"]
        n_proc = ckpt["n_proc"]
        n_think = ckpt["n_think"]
        n_act = ckpt["n_act"]
        start_idx = ckpt["next_idx"]
    t0 = time.time()

    for i in range(start_idx, len(samples)):
        sample = samples[i]
        try:
            res = compute_node_ie_single(
                model,
                saes,
                sample["prompt"],
                tokenizer,
                think_id,
                act_ids,
                device,
            )
        except Exception as e:
            print(f"  [{i}] ERROR: {e}", flush=True)
            model.zero_grad(set_to_none=True)
            continue

        is_think = sample["binary_label"] == 1
        for l, (ie, z, m_val) in res.items():
            ie_sum[l] += ie
            ie_abs_sum[l] += ie.abs()
            z_sum[l] += z
            metrics[l].append(m_val)
            (ie_think_sum if is_think else ie_act_sum)[l] += ie

        n_proc += 1
        if is_think:
            n_think += 1
        else:
            n_act += 1

        first_l = list(res.keys())[0]
        max_ie = max(res[l][0].abs().max().item() for l in res)
        label = "THINK" if is_think else "ACT"
        rate = n_proc / (time.time() - t0)
        print(
            f"  [{i + 1}/{len(samples)}] {label:5s} m={res[first_l][2]:+.3f} |IE|_max={max_ie:.4f} ({rate:.1f}/s)",
            flush=True,
        )

        del res
        maybe_save_checkpoint(
            args,
            f"nodes_{args.width}",
            {
                "ie_sum": ie_sum,
                "ie_abs_sum": ie_abs_sum,
                "ie_think_sum": ie_think_sum,
                "ie_act_sum": ie_act_sum,
                "z_sum": z_sum,
                "metrics": metrics,
                "n_proc": n_proc,
                "n_think": n_think,
                "n_act": n_act,
                "next_idx": i + 1,
            },
            i,
            len(samples),
        )
        cleanup_memory()

    if n_proc == 0:
        print("No samples processed!")
        return None

    # Aggregate and rank
    node_results = {}
    for l in saes:
        ie_mean = ie_sum[l] / n_proc
        ie_abs_mean = ie_abs_sum[l] / n_proc
        ranked = ie_abs_mean.argsort(descending=True)
        node_results[l] = {
            "ie_mean": ie_mean,
            "ie_abs_mean": ie_abs_mean,
            "ie_think_sum": ie_think_sum[l],
            "ie_act_sum": ie_act_sum[l],
            "z_mean": z_sum[l] / n_proc,
            "ranked": ranked,
            "metrics": metrics[l],
        }

    # Print summary
    print(
        f"\n{'=' * 70}\nNODE IE (n={n_proc}, think={n_think}, act={n_act})\n{'=' * 70}"
    )
    for l in sorted(node_results):
        nr = node_results[l]
        print(f"\n--- Layer {l} ({n_latents[l]} latents) ---")
        print(
            f"{'Rank':>4} {'Latent':>8} {'|IE|':>10} {'IE_dir':>10} {'z_mean':>8} {'Role':>6}"
        )
        print("-" * 60)
        for r in range(min(args.top_n, len(nr["ranked"]))):
            idx = nr["ranked"][r].item()
            sign = "think+" if nr["ie_mean"][idx] > 0 else "act+"
            print(
                f"  {r + 1:>4} {idx:>8} {nr['ie_abs_mean'][idx]:>10.6f} {nr['ie_mean'][idx]:>+10.6f} {nr['z_mean'][idx]:>8.3f} {sign:>6}"
            )

    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    save_path = os.path.join(args.out_dir, f"nodes_{args.width}.pt")
    atomic_torch_save(
        {
            "node_results": node_results,
            "n_processed": n_proc,
            "n_think": n_think,
            "n_act": n_act,
            "layers": list(saes.keys()),
            "width": args.width,
            "n_latents": n_latents,
        },
        save_path,
    )
    print(f"\nSaved: {save_path}")

    # JSON summary
    json_path = os.path.join(args.out_dir, f"nodes_{args.width}.json")
    json_out = {
        "n_processed": n_proc,
        "n_think": n_think,
        "n_act": n_act,
        "width": args.width,
        "layers": list(saes.keys()),
        "top_features_per_layer": {},
    }
    for l in sorted(node_results):
        nr = node_results[l]
        json_out["top_features_per_layer"][str(l)] = [
            {
                "rank": r + 1,
                "latent_id": nr["ranked"][r].item(),
                "ie_abs_mean": nr["ie_abs_mean"][nr["ranked"][r].item()].item(),
                "ie_directional": nr["ie_mean"][nr["ranked"][r].item()].item(),
                "z_mean": nr["z_mean"][nr["ranked"][r].item()].item(),
            }
            for r in range(min(args.top_n, len(nr["ranked"])))
        ]
    atomic_json_dump(json_out, json_path, indent=2)
    print(f"Saved: {json_path}")
    clear_checkpoint(args.out_dir, f"nodes_{args.width}")

    return node_results


# ══════════════════════════════════════════════════════════════════════
# Phase 2: Cross-layer Edge IE
# ══════════════════════════════════════════════════════════════════════


def compute_edge_ie_single(
    model,
    saes,
    prompt,
    tokenizer,
    think_id,
    act_ids,
    device,
    top_features,
):
    """Edge IE between top features at adjacent SAE layers for one example.

    Injects differentiable SAE reconstruction at upstream layer, captures h
    at downstream layer with gradient, encodes through downstream SAE, then
    backward from each downstream feature to get dz_b_j/dz_a_i * z_a_i.
    """
    inputs = build_inputs(tokenizer, prompt, device)
    layers_sorted = sorted(saes.keys())

    # Capture hidden states (no grad)
    captured = {}
    handles = []
    for li in layers_sorted:

        def make_hook(layer_idx):
            def hook(module, inp, out):
                h = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                captured[layer_idx] = h.detach().float().cpu()

            return hook

        handles.append(get_model_layers(model)[li].register_forward_hook(make_hook(li)))

    with torch.no_grad():
        model(**inputs, output_hidden_states=False)
    for h in handles:
        h.remove()
    # Encode all layers
    z_all = {
        li: jumprelu_encode(captured[li], saes[li]).detach().squeeze(0)
        for li in layers_sorted
    }

    edges = {}
    z_top = {}

    for pair_idx in range(len(layers_sorted) - 1):
        La, Lb = layers_sorted[pair_idx], layers_sorted[pair_idx + 1]
        top_a, top_b = top_features[La], top_features[Lb]
        z_a_full, z_b_full = z_all[La], z_all[Lb]

        z_top[La] = z_a_full[top_a]
        z_top[Lb] = z_b_full[top_b]

        # Differentiable upstream reconstruction
        z_a_diff = z_a_full.unsqueeze(0).clone().requires_grad_(True)
        h_hat_a = z_a_diff @ saes[La]["w_dec"] + saes[La]["b_dec"]

        def make_inject_hook(h_hat_ref):
            def hook(module, inp, out):
                dtype = out[0].dtype if isinstance(out, tuple) else out.dtype
                h_gpu = h_hat_ref.to(device=device, dtype=dtype)
                if isinstance(out, tuple):
                    mod = out[0].clone()
                    mod[:, -1, :] = h_gpu
                    return (mod,) + out[1:]
                mod = out.clone()
                mod[:, -1, :] = h_gpu
                return mod

            return hook

        # Capture h at downstream layer with gradient
        h_b_store = {}

        def capture_b_hook(module, inp, out):
            h = (
                out[0][:, -1, :].float()
                if isinstance(out, tuple)
                else out[:, -1, :].float()
            )
            h_b_store["h"] = h

        handle_a = get_model_layers(model)[La].register_forward_hook(
            make_inject_hook(h_hat_a)
        )
        handle_b = get_model_layers(model)[Lb].register_forward_hook(capture_b_hook)

        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            model(**inputs, output_hidden_states=False, logits_to_keep=1)
        handle_a.remove()
        handle_b.remove()

        if "h" not in h_b_store:
            edges[(La, Lb)] = torch.zeros(len(top_a), len(top_b))
            continue

        h_b = h_b_store["h"].cpu()
        if h_b.dim() == 1:
            h_b = h_b.unsqueeze(0)

        # Encode downstream with pass-through STE for JumpReLU threshold
        pre_act = h_b @ saes[Lb]["w_enc"] + saes[Lb]["b_enc"]
        active_mask = (pre_act > saes[Lb]["threshold"]).float()
        z_b_encoded = F.relu(pre_act) * active_mask

        # Edge matrix: one backward per downstream feature
        edge_matrix = torch.zeros(len(top_a), len(top_b))
        for j_idx, j_feat in enumerate(top_b.tolist()):
            if z_b_encoded[0, j_feat].item() == 0:
                continue
            model.zero_grad(set_to_none=True)
            if z_a_diff.grad is not None:
                z_a_diff.grad.zero_()
            z_b_encoded[0, j_feat].backward(retain_graph=True)
            if z_a_diff.grad is not None:
                grad_a = z_a_diff.grad.squeeze(0)
                edge_matrix[:, j_idx] = (grad_a[top_a] * z_a_full[top_a]).detach()

        edges[(La, Lb)] = edge_matrix
        del h_hat_a, z_a_diff, z_b_encoded, pre_act

    return edges, z_top


def run_edge_phase(
    args, model, tokenizer, saes, samples, think_id, act_ids, device, node_results
):
    # Top features per layer from node results
    top_features = {}
    for l in sorted(saes.keys()):
        if l in node_results:
            top_features[l] = node_results[l]["ranked"][: args.edge_top_k]
        else:
            top_features[l] = torch.arange(saes[l]["w_enc"].shape[1])

    layers_sorted = sorted(saes.keys())
    pairs = [
        (layers_sorted[i], layers_sorted[i + 1]) for i in range(len(layers_sorted) - 1)
    ]

    print(
        f"\n{'=' * 70}\nEDGE IE\n  Layers: {layers_sorted}\n  Top-k: {args.edge_top_k}\n  Pairs: {pairs}\n{'=' * 70}"
    )

    edge_sums = {
        (La, Lb): torch.zeros(len(top_features[La]), len(top_features[Lb]))
        for La, Lb in pairs
    }
    n_proc = 0
    start_idx = 0
    ckpt = load_checkpoint(args.out_dir, f"edges_{args.width}")
    if ckpt is not None:
        edge_sums = ckpt["edge_sums"]
        n_proc = ckpt["n_proc"]
        start_idx = ckpt["next_idx"]
    t0 = time.time()

    for i in range(start_idx, len(samples)):
        sample = samples[i]
        try:
            edges, z_top = compute_edge_ie_single(
                model,
                saes,
                sample["prompt"],
                tokenizer,
                think_id,
                act_ids,
                device,
                top_features,
            )
        except Exception as e:
            print(f"  [{i}] ERROR: {e}", flush=True)
            model.zero_grad(set_to_none=True)
            continue

        for key, mat in edges.items():
            edge_sums[key] += mat

        n_proc += 1
        max_edge = max(mat.abs().max().item() for mat in edges.values()) if edges else 0
        rate = n_proc / (time.time() - t0)
        print(
            f"  [{i + 1}/{len(samples)}] |edge|_max={max_edge:.4f} ({rate:.1f}/s)",
            flush=True,
        )

        del edges, z_top
        maybe_save_checkpoint(
            args,
            f"edges_{args.width}",
            {"edge_sums": edge_sums, "n_proc": n_proc, "next_idx": i + 1},
            i,
            len(samples),
        )
        cleanup_memory()

    if n_proc == 0:
        print("No samples processed!")
        return None

    edge_means = {k: v / n_proc for k, v in edge_sums.items()}

    # Print top edges per pair
    print(f"\n{'=' * 70}\nEDGE RESULTS (n={n_proc})\n{'=' * 70}")
    all_edges = []
    for (La, Lb), mat in sorted(edge_means.items()):
        flat = mat.abs().flatten()
        topk = min(args.top_n, flat.numel())
        vals, idxs = flat.topk(topk)
        print(f"\n--- L{La} -> L{Lb} ---")
        print(f"{'Rank':>4} {'Src':>12} {'Dst':>12} {'|Edge|':>10} {'Edge':>10}")
        print("-" * 55)
        for r in range(topk):
            fi = idxs[r].item()
            i_a, i_b = fi // mat.shape[1], fi % mat.shape[1]
            feat_a, feat_b = top_features[La][i_a].item(), top_features[Lb][i_b].item()
            ev = mat[i_a, i_b].item()
            print(
                f"  {r + 1:>4} L{La}#{feat_a:>6} L{Lb}#{feat_b:>6} {abs(ev):>10.6f} {ev:>+10.6f}"
            )
            all_edges.append(
                {
                    "src_layer": La,
                    "src_feat": feat_a,
                    "dst_layer": Lb,
                    "dst_feat": feat_b,
                    "edge_abs": abs(ev),
                    "edge_val": ev,
                }
            )

    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    atomic_torch_save(
        {
            "edge_means": edge_means,
            "top_features": top_features,
            "n_processed": n_proc,
            "layers": layers_sorted,
            "width": args.width,
            "edge_top_k": args.edge_top_k,
        },
        os.path.join(args.out_dir, f"edges_{args.width}.pt"),
    )

    atomic_json_dump(
        {
            "n_processed": n_proc,
            "width": args.width,
            "layers": layers_sorted,
            "edge_top_k": args.edge_top_k,
            "top_edges": all_edges[:100],
        },
        os.path.join(args.out_dir, f"edges_{args.width}.json"),
        indent=2,
    )
    print(f"Saved: {args.out_dir}/edges_{args.width}.*")
    clear_checkpoint(args.out_dir, f"edges_{args.width}")

    return edge_means


# ══════════════════════════════════════════════════════════════════════
# Phase 3: Subgraph Validation (Necessity + Sufficiency)
# ══════════════════════════════════════════════════════════════════════


def run_validate_phase(
    args, model, tokenizer, saes, samples, think_id, act_ids, device, node_results
):
    """Validate the recovered circuit via necessity and sufficiency tests.

    Uses cached hidden states — no live WebShop needed.

    Necessity: zero-ablate circuit features, measure metric drop.
      If the circuit matters, removing it should decrease |m| toward 0.
    Sufficiency: preserve ONLY circuit features (zero all others), measure
      how much of the metric is retained.
      If the circuit is sufficient, the metric should be close to the full SAE reconstruction.

    Tests at multiple circuit sizes (top-k thresholds) to show the
    circuit captures the metric with a sparse subset of features.
    """
    layers_sorted = sorted(saes.keys())
    circuit_sizes = args.circuit_sizes or [5, 10, 20, 50, 100]

    print(
        f"\n{'=' * 70}\nSUBGRAPH VALIDATION\n  Layers: {layers_sorted}\n  Circuit sizes (top-k per layer): {circuit_sizes}\n{'=' * 70}"
    )

    # For each sample: compute metric under full-SAE, ablated-circuit, preserved-circuit
    results_by_k = {
        k: {
            "full_metrics": [],
            "ablated_metrics": [],
            "preserved_metrics": [],
            "labels": [],
        }
        for k in circuit_sizes
    }

    n_proc = 0
    start_idx = 0
    ckpt = load_checkpoint(args.out_dir, f"validation_{args.width}")
    if ckpt is not None:
        results_by_k = ckpt["results_by_k"]
        n_proc = ckpt["n_proc"]
        start_idx = ckpt["next_idx"]
    t0 = time.time()

    for i in range(start_idx, len(samples)):
        sample = samples[i]
        prompt = sample["prompt"]
        inputs = build_inputs(tokenizer, prompt, device)

        # Capture hidden states at all SAE layers
        captured = {}
        handles = []
        for li in layers_sorted:

            def make_hook(layer_idx):
                def hook(module, inp, out):
                    h = out[0][:, -1, :] if isinstance(out, tuple) else out[:, -1, :]
                    captured[layer_idx] = h.detach().float().cpu()

                return hook

            handles.append(
                get_model_layers(model)[li].register_forward_hook(make_hook(li))
            )

        try:
            with torch.no_grad():
                model(**inputs, output_hidden_states=False)
        except Exception as e:
            print(f"  [{i}] ERROR (capture): {e}", flush=True)
            for h in handles:
                h.remove()
            continue
        for h in handles:
            h.remove()

        # Encode through SAEs
        z_all = {}
        for li in layers_sorted:
            z_all[li] = jumprelu_encode(captured[li], saes[li]).detach().squeeze(0)

        for k in circuit_sizes:
            # Get circuit features (top-k by |IE| at each layer)
            circuit_mask = {}
            for li in layers_sorted:
                if li not in node_results:
                    continue
                top_k_indices = node_results[li]["ranked"][:k]
                mask = torch.zeros(z_all[li].shape[0], dtype=torch.bool)
                mask[top_k_indices] = True
                circuit_mask[li] = mask

            # Full SAE: inject h_hat = z @ w_dec + b_dec at each layer
            # Ablated: zero circuit features, keep rest
            # Preserved: keep circuit features, zero rest

            for condition in ["full", "ablated", "preserved"]:

                def make_condition_hook(layer_idx, z_vec, mask, cond):
                    def hook(module, inp, out):
                        z_mod = z_vec.clone()
                        if cond == "ablated":
                            z_mod[mask] = 0  # remove circuit
                        elif cond == "preserved":
                            z_mod[~mask] = 0  # keep only circuit
                        # full: use z_mod as-is
                        h_hat = (
                            z_mod.unsqueeze(0) @ saes[layer_idx]["w_dec"]
                            + saes[layer_idx]["b_dec"]
                        )
                        dtype = out[0].dtype if isinstance(out, tuple) else out.dtype
                        h_gpu = h_hat.to(device=device, dtype=dtype)
                        if isinstance(out, tuple):
                            mod = out[0].clone()
                            mod[:, -1, :] = h_gpu
                            return (mod,) + out[1:]
                        mod = out.clone()
                        mod[:, -1, :] = h_gpu
                        return mod

                    return hook

                hooks = []
                for li in layers_sorted:
                    if li not in circuit_mask:
                        continue
                    hooks.append(
                        get_model_layers(model)[li].register_forward_hook(
                            make_condition_hook(
                                li, z_all[li], circuit_mask[li], condition
                            )
                        )
                    )

                try:
                    with torch.no_grad():
                        outputs = model(
                            **inputs, output_hidden_states=False, logits_to_keep=1
                        )
                    m = compute_metric(
                        outputs.logits[0, -1, :], think_id, act_ids
                    ).item()
                except Exception as e:
                    print(f"  [{i}] ERROR ({condition}): {e}", flush=True)
                    m = float("nan")
                finally:
                    for h in hooks:
                        h.remove()

                if condition == "full":
                    results_by_k[k]["full_metrics"].append(m)
                elif condition == "ablated":
                    results_by_k[k]["ablated_metrics"].append(m)
                else:
                    results_by_k[k]["preserved_metrics"].append(m)

            results_by_k[k]["labels"].append(sample["binary_label"])

        n_proc += 1
        rate = n_proc / (time.time() - t0)
        print(f"  [{i + 1}/{len(samples)}] ({rate:.1f}/s)", flush=True)
        maybe_save_checkpoint(
            args,
            f"validation_{args.width}",
            {"results_by_k": results_by_k, "n_proc": n_proc, "next_idx": i + 1},
            i,
            len(samples),
        )
        cleanup_memory()

    if n_proc == 0:
        print("No samples processed!")
        return None

    # Compute validation scores
    print(f"\n{'=' * 70}\nVALIDATION RESULTS (n={n_proc})\n{'=' * 70}")
    print(
        f"{'k':>5} {'m_full':>10} {'m_ablated':>10} {'m_preserved':>12} {'necessity':>10} {'sufficiency':>12}"
    )
    print("-" * 70)

    validation_results = {}
    for k in circuit_sizes:
        r = results_by_k[k]
        full = np.array(r["full_metrics"])
        ablated = np.array(r["ablated_metrics"])
        preserved = np.array(r["preserved_metrics"])
        labels = np.array(r["labels"])

        # Filter NaN
        valid = ~(np.isnan(full) | np.isnan(ablated) | np.isnan(preserved))
        full, ablated, preserved, labels = (
            full[valid],
            ablated[valid],
            preserved[valid],
            labels[valid],
        )

        if len(full) == 0:
            continue

        m_full = np.mean(np.abs(full))
        m_ablated = np.mean(np.abs(ablated))
        m_preserved = np.mean(np.abs(preserved))

        # Necessity: how much does ablation reduce metric magnitude?
        # 1.0 = complete drop, 0.0 = no effect
        necessity = 1.0 - (m_ablated / m_full) if m_full > 0 else 0.0

        # Sufficiency: how much of the metric does the circuit alone retain?
        # 1.0 = full retention, 0.0 = nothing retained
        sufficiency = m_preserved / m_full if m_full > 0 else 0.0

        # Also compute sign-accuracy: does the circuit predict the correct direction?
        full_correct = np.mean((full > 0) == (labels == 1))
        preserved_correct = np.mean((preserved > 0) == (labels == 1))
        ablated_correct = np.mean((ablated > 0) == (labels == 1))

        print(
            f"  {k:>5} {m_full:>10.3f} {m_ablated:>10.3f} {m_preserved:>12.3f} {necessity:>10.3f} {sufficiency:>12.3f}"
        )

        validation_results[k] = {
            "m_full_mean": float(m_full),
            "m_ablated_mean": float(m_ablated),
            "m_preserved_mean": float(m_preserved),
            "necessity": float(necessity),
            "sufficiency": float(sufficiency),
            "sign_acc_full": float(full_correct),
            "sign_acc_preserved": float(preserved_correct),
            "sign_acc_ablated": float(ablated_correct),
            "n_valid": int(valid.sum()),
        }

    print(f"\nSign accuracy (m > 0 predicts think):")
    print(f"{'k':>5} {'full':>8} {'ablated':>8} {'preserved':>10}")
    for k, vr in validation_results.items():
        print(
            f"  {k:>5} {vr['sign_acc_full']:>8.3f} {vr['sign_acc_ablated']:>8.3f} {vr['sign_acc_preserved']:>10.3f}"
        )

    # Save
    os.makedirs(args.out_dir, exist_ok=True)
    json_path = os.path.join(args.out_dir, f"validation_{args.width}.json")
    atomic_json_dump(
        {
            "n_processed": n_proc,
            "width": args.width,
            "layers": layers_sorted,
            "results": validation_results,
        },
        json_path,
        indent=2,
    )
    print(f"\nSaved: {json_path}")
    clear_checkpoint(args.out_dir, f"validation_{args.width}")

    return validation_results


# ══════════════════════════════════════════════════════════════════════
# Synthetic gradient test
# ══════════════════════════════════════════════════════════════════════


def test_gradient_flow():
    """Validate IE computation with synthetic model — node IE, edge IE, inactive features."""
    print("=" * 60)
    print("SYNTHETIC GRADIENT FLOW TEST")
    print("=" * 60)

    d_model, n_latents, vocab_size = 8, 16, 10
    torch.manual_seed(42)

    def make_sae():
        return {
            "w_enc": torch.randn(d_model, n_latents) * 0.1,
            "b_enc": torch.zeros(n_latents),
            "w_dec": torch.randn(n_latents, d_model) * 0.1,
            "b_dec": torch.zeros(d_model),
            "threshold": torch.full((n_latents,), 0.01),
        }

    sae_a, sae_b = make_sae(), make_sae()
    transform = torch.nn.Sequential(
        torch.nn.Linear(d_model, d_model),
        torch.nn.ReLU(),
        torch.nn.Linear(d_model, d_model),
    )
    post = torch.nn.Sequential(
        torch.nn.Linear(d_model, d_model),
        torch.nn.ReLU(),
        torch.nn.Linear(d_model, vocab_size),
    )
    ok = True

    # Test 1: Node IE
    print("\n[TEST 1] Node IE")
    h_a = torch.randn(1, d_model) * 0.5
    z_a = jumprelu_encode(h_a, sae_a).detach()
    z_diff = z_a.clone().requires_grad_(True)
    h_hat = z_diff @ sae_a["w_dec"] + sae_a["b_dec"]
    logits = post(transform(h_hat))
    lp = F.log_softmax(logits.squeeze(0), dim=0)
    metric = lp[0] - lp[1]
    metric.backward()

    ie = z_diff.grad.squeeze(0) * z_a.squeeze(0)

    # Numerical validation
    ie_num = torch.zeros(n_latents)
    for i in range(n_latents):
        if z_a[0, i] == 0:
            continue
        z_mod = z_a.clone()
        z_mod[0, i] = 0
        h_mod = z_mod @ sae_a["w_dec"] + sae_a["b_dec"]
        lp_mod = F.log_softmax(post(transform(h_mod)).squeeze(0), dim=0)
        ie_num[i] = metric.item() - (lp_mod[0] - lp_mod[1]).item()

    corr = torch.corrcoef(torch.stack([ie.detach(), ie_num]))[0, 1].item()
    print(f"  Correlation: {corr:.4f}", "PASS" if corr > 0.95 else "WARN")
    ok = ok and corr > 0.95

    # Test 2: Edge IE
    print("\n[TEST 2] Edge IE")
    z_a2 = z_a.clone().detach()
    z_diff2 = z_a2.clone().requires_grad_(True)
    h_hat2 = z_diff2 @ sae_a["w_dec"] + sae_a["b_dec"]
    h_b = transform(h_hat2)
    z_b = jumprelu_encode(h_b, sae_b)

    active_b = (z_b.squeeze(0) > 0).nonzero(as_tuple=True)[0]
    if len(active_b) > 0:
        j = active_b[0].item()
        z_b[0, j].backward(retain_graph=True)
        grad = (
            z_diff2.grad.squeeze(0)
            if z_diff2.grad is not None
            else torch.zeros(n_latents)
        )
        edge_ie = grad * z_a2.squeeze(0)

        edge_num = torch.zeros(n_latents)
        z_b_orig = z_b[0, j].item()
        for i in range(n_latents):
            if z_a2[0, i] == 0:
                continue
            z_mod = z_a2.clone()
            z_mod[0, i] = 0
            h_mod = z_mod @ sae_a["w_dec"] + sae_a["b_dec"]
            z_b_mod = jumprelu_encode(transform(h_mod), sae_b)
            edge_num[i] = z_b_orig - z_b_mod[0, j].item()

        active_a = z_a2.squeeze(0) > 0
        if active_a.sum() > 1:
            corr2 = torch.corrcoef(
                torch.stack([edge_ie[active_a].detach(), edge_num[active_a]])
            )[0, 1].item()
            print(f"  Correlation: {corr2:.4f}", "PASS" if corr2 > 0.85 else "WARN")
        else:
            print("  SKIP: too few active")

    # Test 3: Inactive features have zero IE
    print("\n[TEST 3] Inactive features")
    inactive = z_a.squeeze(0) == 0
    if inactive.any() and ie[inactive].abs().sum() == 0:
        print("  PASS: IE=0 for inactive")
    elif not inactive.any():
        print("  SKIP: all active")
    else:
        print("  FAIL: non-zero IE for inactive")
        ok = False

    print(f"\n{'ALL TESTS PASSED' if ok else 'ISSUES DETECTED'}")
    return ok


# ══════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════


def main():
    parser = argparse.ArgumentParser(
        description="Sparse feature circuit discovery (Marks et al. 2025)"
    )
    parser.add_argument(
        "--phase",
        choices=["nodes", "edges", "validate", "all"],
        default=env_str("CIRCUIT_PHASE"),
    )
    parser.add_argument("--data", default=env_opt_path("CIRCUIT_DATA"))
    parser.add_argument("--width", default=env_str("WIDTH"))
    parser.add_argument("--l0", default=env_str("L0"))
    parser.add_argument("--cache-dir", default=env_opt_path("CACHE_DIR"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", default=env_opt_path("CIRCUITS_OUT"))
    parser.add_argument(
        "--top-n",
        type=int,
        default=env_int("TOP_N"),
        help="Top features to display per layer",
    )
    parser.add_argument(
        "--edge-top-k",
        type=int,
        default=env_int("EDGE_TOP_K"),
        help="Top-k features per layer for edges",
    )
    parser.add_argument("--max-samples", type=int, default=env_opt_int("MAX_SAMPLES"))
    parser.add_argument(
        "--node-results",
        default=env_opt_path("NODE_RESULTS"),
        help="Path to nodes .pt file (skip node phase)",
    )
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=env_int_list("SAE_LAYERS"),
        help="SAE layers",
    )
    parser.add_argument(
        "--circuit-sizes",
        type=int,
        nargs="+",
        default=env_int_list("CIRCUIT_SIZES"),
        help="Top-k sizes for validation",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=env_float("VAL_SPLIT"),
        help="Fraction of samples held out for validation",
    )
    parser.add_argument(
        "--seed", type=int, default=env_int("SEED"), help="Random seed for val split"
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=env_int("CHECKPOINT_EVERY"),
        help="Save resumable checkpoints every N samples (0 disables)",
    )
    parser.add_argument("--test-gradient", action="store_true")
    args = parser.parse_args()

    if args.test_gradient:
        test_gradient_flow()
        return

    layers = args.layers

    print(f"[DATA] Loading from {args.data}...")
    all_samples = load_data(args.data, args.max_samples)
    n_think = sum(1 for s in all_samples if s["binary_label"] == 1)
    print(
        f"[DATA] {len(all_samples)} samples ({n_think} think, {len(all_samples) - n_think} act)"
    )

    # Train/val split: discovery on train, validation on held-out val
    if args.val_split > 0:
        rng = np.random.RandomState(args.seed)
        sessions = sorted({s["session_id"] for s in all_samples})
        n_val = int(len(sessions) * args.val_split)
        session_order = rng.permutation(len(sessions))
        val_sessions = {sessions[i] for i in session_order[:n_val].tolist()}
        train_sessions = {sessions[i] for i in session_order[n_val:].tolist()}
        train_samples = [s for s in all_samples if s["session_id"] in train_sessions]
        val_samples = [s for s in all_samples if s["session_id"] in val_sessions]
        nt = sum(1 for s in train_samples if s["binary_label"] == 1)
        nv = sum(1 for s in val_samples if s["binary_label"] == 1)
        print(
            f"[SPLIT] train={len(train_samples)} ({nt} think), val={len(val_samples)} ({nv} think)"
        )
    else:
        train_samples = all_samples
        val_samples = all_samples
        print("[SPLIT] No split — using all samples for both discovery and validation")

    device = torch.device(
        env_str("MODEL_DEVICE") if torch.cuda.is_available() else "cpu"
    )
    print(f"[MODEL] Loading {args.model} (device={device})...")
    model_name, tokenizer, model = load_model_and_tokenizer(args.model)
    model.eval()
    model.requires_grad_(False)

    print(f"[MODEL] Loaded: {model_name}")

    think_id, search_id, click_id = get_decision_token_ids(tokenizer)
    act_ids = [search_id, click_id]
    print(f"[TOKENS] think={think_id}, search={search_id}, click={click_id}")

    print(f"[SAE] Loading layers {layers}, width {args.width}...")
    saes = load_all_saes(layers, args.width, args.l0, args.cache_dir)
    if not saes:
        raise RuntimeError("No SAEs loaded!")

    # Phase 1: Node IE (on train split)
    node_results = None
    if args.phase in ("nodes", "all"):
        print(f"\n{'=' * 70}\nPHASE 1: NODE IE\n{'=' * 70}")
        node_results = run_node_phase(
            args, model, tokenizer, saes, train_samples, think_id, act_ids, device
        )

    # Load node results if needed for subsequent phases
    if node_results is None and args.node_results:
        print(f"\n[LOAD] {args.node_results}...")
        node_results = torch.load(args.node_results, weights_only=False)["node_results"]
    elif node_results is None and args.phase in ("edges", "validate"):
        raise RuntimeError(
            "Need node results. Run --phase nodes first or provide --node-results"
        )

    # Phase 2: Edge IE (on train split)
    if args.phase in ("edges", "all"):
        print(f"\n{'=' * 70}\nPHASE 2: EDGE IE\n{'=' * 70}")
        run_edge_phase(
            args,
            model,
            tokenizer,
            saes,
            train_samples,
            think_id,
            act_ids,
            device,
            node_results,
        )

    # Phase 3: Subgraph Validation (on val split)
    if args.phase in ("validate", "all"):
        print(f"\n{'=' * 70}\nPHASE 3: SUBGRAPH VALIDATION\n{'=' * 70}")
        run_validate_phase(
            args,
            model,
            tokenizer,
            saes,
            val_samples,
            think_id,
            act_ids,
            device,
            node_results,
        )


if __name__ == "__main__":
    main()
