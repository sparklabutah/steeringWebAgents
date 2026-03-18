"""Collect hidden-state data from ReAct WebShop episodes.

Runs the ReAct loop and extracts hidden states from all transformer layers
at each decision point. Output: one .pt file per step in the output directory.

Usage:
  python collect_data.py --episodes "$EPISODES" --out "$COLLECT_OUT"
"""

import argparse
import os
import re
import warnings

import requests
import torch

from config import env_flag, env_int, env_opt_int, env_opt_path
from utils import (
    DEFAULT_MODEL,
    DEFAULT_WEBSHOP_URL,
    build_inputs,
    decode_text,
    extract_action,
    generation_eos_ids,
    get_eos_token_id,
    get_model_device,
    get_num_layers,
    atomic_json_dump,
    atomic_torch_save,
    cleanup_memory,
    load_model_and_tokenizer,
)
from webshop_env import (
    REACT_PROMPT,
    WebshopEnv,
    action_to_binary_label,
    action_to_label,
    set_url,
)

warnings.filterwarnings("ignore")


def session_exists(webshop_url, session_id, timeout=10):
    try:
        r = requests.get(f"{webshop_url}/{session_id}", timeout=timeout)
    except Exception:
        return False
    if r.status_code != 200:
        return False
    return bool(re.search(r"Instruction:\s*<br>", r.text))


def detect_episode_count(webshop_url, max_probe=5000, miss_limit=5):
    last_valid = -1
    misses = 0
    for i in range(max_probe):
        if session_exists(webshop_url, f"fixed_{i}"):
            last_valid = i
            misses = 0
            continue
        if last_valid >= 0:
            misses += 1
            if misses >= miss_limit:
                break
    if last_valid < 0:
        raise RuntimeError(f"No valid fixed_* tasks found at {webshop_url}")
    return last_valid + 1


def session_snapshot(state):
    snap = {}
    for k, v in state.items():
        if isinstance(v, dict):
            snap[k] = dict(v)
        elif isinstance(v, list):
            snap[k] = list(v)
        else:
            snap[k] = v
    return snap


def collect(
    episodes,
    out_dir,
    webshop_url,
    model_name,
    start_episode=None,
    max_new_tokens=None,
    save_hidden_states=None,
):
    if start_episode is None:
        start_episode = env_int("COLLECT_START_EPISODE")
    if max_new_tokens is None:
        max_new_tokens = env_int("MAX_NEW_TOKENS")
    if save_hidden_states is None:
        save_hidden_states = env_flag("SAVE_HIDDEN_STATES")
    set_url(webshop_url)
    os.makedirs(out_dir, exist_ok=True)
    env = WebshopEnv()

    print(f"[INIT] Loading {model_name}...", flush=True)
    model_name, tokenizer, model = load_model_and_tokenizer(model_name)
    device = get_model_device(model)
    num_layers = get_num_layers(model)
    print(f"[INIT] Model loaded: {model_name}. {num_layers} layers.", flush=True)

    total_saved = 0

    for ep in range(episodes):
        session_id = f"fixed_{start_episode + ep}"
        done_path = os.path.join(out_dir, f"{session_id}.done.json")
        if os.path.exists(done_path):
            print(f"[SKIP] {session_id} already complete", flush=True)
            continue
        print(f"\n{'=' * 50}\nEpisode {ep} ({session_id})\n{'=' * 50}", flush=True)

        action = "reset"
        prompt = ""

        for step in range(15):
            res = env.step(session_id, action)
            observation = res[0]

            if action.startswith("think"):
                observation = "OK."

            if step:
                prompt += f" {action}\nObservation: {observation}\n\nAction:"
            else:
                prompt += f"{observation}\n\nAction:"

            if res[2]:  # done
                print(f"  Done. Reward: {res[1]}", flush=True)
                break

            full_prompt = REACT_PROMPT + prompt
            state = session_snapshot(env.sessions[session_id])
            inputs = build_inputs(tokenizer, full_prompt, device)

            with torch.no_grad():
                outputs = model(**inputs, output_hidden_states=True, logits_to_keep=1)
                all_hidden = torch.stack(
                    [h[0, -1, :].cpu() for h in outputs.hidden_states[1:]]
                )
                out = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=get_eos_token_id(tokenizer),
                    eos_token_id=generation_eos_ids(tokenizer),
                )

            generated = decode_text(
                tokenizer,
                out[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            action = extract_action(generated)

            label = action_to_label(action)
            binary_label = action_to_binary_label(action)
            if label is not None:
                save_path = os.path.join(out_dir, f"{session_id}_step{step}.pt")
                payload = {
                    "label": label,
                    "binary_label": binary_label,
                    "action": action,
                    "session_id": session_id,
                    "step": step,
                    "prompt": full_prompt,
                    "observation": observation,
                    "page_type": state.get("page_type"),
                    "session_state": state,
                    "reward": res[1],
                    "model_name": model_name,
                }
                if save_hidden_states:
                    payload["hidden_states"] = all_hidden
                atomic_torch_save(
                    payload,
                    save_path,
                )
                total_saved += 1
                tag = ["think", "search", "click"][label]
                print(
                    f"  step {step}: {tag:6s} -> saved ({all_hidden.shape})", flush=True
                )
            else:
                print(f"  step {step}: SKIP ({action[:40]})", flush=True)
        atomic_json_dump(
            {"session_id": session_id, "completed": True},
            done_path,
            indent=2,
        )
        cleanup_memory()
    print(f"\n[DONE] Saved {total_saved} samples to {out_dir}/", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=env_opt_int("EPISODES"))
    parser.add_argument("--out", type=str, default=env_opt_path("COLLECT_OUT"))
    parser.add_argument("--url", type=str, default=DEFAULT_WEBSHOP_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-probe", type=int, default=env_int("COLLECT_MAX_PROBE"))
    parser.add_argument(
        "--start-episode", type=int, default=env_int("COLLECT_START_EPISODE")
    )
    parser.add_argument("--max-new-tokens", type=int, default=env_int("MAX_NEW_TOKENS"))
    parser.add_argument(
        "--save-hidden-states",
        action="store_true",
        default=env_flag("SAVE_HIDDEN_STATES"),
    )
    args = parser.parse_args()

    episodes = args.episodes
    if episodes is None:
        total = detect_episode_count(args.url, max_probe=args.max_probe)
        episodes = total - args.start_episode
        if episodes <= 0:
            raise RuntimeError(
                f"No tasks remain after start offset {args.start_episode} (total={total})"
            )
        print(f"[INIT] Detected {episodes} fixed tasks at {args.url}", flush=True)

    collect(
        episodes,
        args.out,
        args.url,
        args.model,
        args.start_episode,
        args.max_new_tokens,
        args.save_hidden_states,
    )
