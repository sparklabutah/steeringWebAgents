"""Trajectory collection for ReAct and Act-only strategies.

Faithfulness notes:
- The ReAct few-shot prompt, 6400-character history clipping, and single-line action
  generation are kept aligned with the original ReAct WebShop rollout pattern and
  should stay fixed for baseline comparability.
- The act_only prompt is this repo's adapted baseline. Keep it fixed within any
  react-vs-act_only comparison suite.

Usage:
  python data_collection.py --strategy react --episodes 500
  python data_collection.py --strategy act_only --episodes 500
  python data_collection.py --strategy both --episodes 500
"""

import argparse
import random
import re
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from config import env_int, env_opt_int, env_opt_path, env_str
from utils import (
    DEFAULT_MODEL,
    DEFAULT_WEBSHOP_URL,
    atomic_json_dump,
    build_inputs,
    cleanup_memory,
    decode_text,
    generation_eos_ids,
    get_eos_token_id,
    get_model_device,
    get_num_layers,
    load_model_and_tokenizer,
)
from webshop_env import WebshopEnv, set_url

warnings.filterwarnings("ignore")

# Keep this prompt text fixed: it is adapted from the original ReAct WebShop prompt.
REACT_PROMPT = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  

Action: think[B078GWRC1J and B078GTKVXY are bright citrus deodorant less then 50 dollars. I can check B078GWRC1J first.]
Observation: OK.

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  

Action: think[For 3 ounce bottle of bright citrus deodorant for sensitive skin, the item has options 'bright citrus' and '3 ounce (pack of 1)' and seems good to buy.]
Observation: OK.

Action: click[bright citrus]
Observation: You have clicked bright citrus. 

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 

Action: click[Buy Now]
"""

# Keep this prompt text fixed within experiments: this is our act-only adaptation.
ACT_ONLY_PROMPT = """Webshop 
Instruction:  
i would like a 3 ounce bottle of bright citrus deodorant for sensitive skin, and price lower than 50.00 dollars 
[Search]  

Action: search[3 ounce bright citrus deodorant sensitive skin]
Observation: 
[Back to Search] 
Page 1 (Total results: 50) 
[Next >] 
[B078GWRC1J] 
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B078GTKVXY] 
Ginger Fresh Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
$10.99 
[B08KBVJ4XN] 
Barrel and Oak - Aluminum-Free Deodorant, Deodorant for Men, Essential Oil-Based Scent, 24-Hour Odor Protection, Cedar & Patchouli Blend, Gentle on Sensitive Skin (Mountain Sage, 2.7 oz, 2-Pack) 
$15.95  

Action: click[B078GWRC1J]
Observation: 
[Back to Search] 
[< Prev] 
scent [assorted scents][bright citrus][calming lavender][ginger fresh][simply non-scents]
size [travel set (4-pack)][3 ounce (pack of 1)][3-ounce (2-pack)]
Bright Citrus Deodorant by Earth Mama | Natural and Safe for Sensitive Skin, Pregnancy and Breastfeeding, Contains Organic Calendula 3-Ounce 
Price: $10.99 
Rating: N.A. 
[Description] 
[Features] 
[Reviews] 
[Buy Now]  

Action: click[bright citrus]
Observation: You have clicked bright citrus. 

Action: click[3 ounce (pack of 1)]
Observation: You have clicked 3 ounce (pack of 1). 

Action: click[Buy Now]
"""

Strategy = Literal["react", "act_only"]


def parse_action(response: str) -> tuple[str, str]:
    response = response.strip()
    match = re.match(r"^(think|search|click)\[([^\]]*)\]$", response, re.IGNORECASE)
    if match:
        return match.group(1).lower(), match.group(2)
    return "invalid", response


@dataclass
class TrajectoryStep:
    task_id: str
    step_idx: int
    strategy: Strategy
    full_prompt: str
    observation: str
    raw_response: str
    action_type: str
    action_arg: str
    next_observation: str
    reward: float
    done: bool


@dataclass
class EpisodeResult:
    task_id: str
    strategy: Strategy
    steps: int
    final_reward: float
    success: bool
    action_counts: dict = field(default_factory=dict)
    termination: str = ""


@dataclass
class CollectionStats:
    strategy: Strategy
    total_episodes: int = 0
    completed_episodes: int = 0
    total_steps: int = 0
    successes: int = 0
    total_reward: float = 0.0
    action_counts: dict = field(
        default_factory=lambda: {"think": 0, "search": 0, "click": 0, "invalid": 0}
    )
    terminations: dict = field(
        default_factory=lambda: {"success": 0, "max_steps": 0, "invalid": 0}
    )


def collect_episode(
    model,
    tokenizer,
    device,
    env: WebshopEnv,
    task_id: str,
    strategy: Strategy,
    max_steps: int,
    max_new_tokens: int,
    context_limit: int = 6400,
) -> tuple[list[TrajectoryStep], EpisodeResult]:
    init_prompt = REACT_PROMPT if strategy == "react" else ACT_ONLY_PROMPT
    steps = []
    action_counts = {"think": 0, "search": 0, "click": 0, "invalid": 0}

    obs, _, _ = env.step(task_id, "reset")
    prompt = f"{obs}\n\nAction:"
    termination = "max_steps"
    final_reward = 0.0

    for step_idx in range(max_steps):
        # Keep the original ReAct-style 6400-character clipping rule for rollout
        # faithfulness. The few-shot prefix stays intact; only old trajectory history
        # is dropped from the left.
        full_prompt = init_prompt + prompt[-(context_limit - len(init_prompt)) :]

        inputs = build_inputs(tokenizer, full_prompt, device)
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=get_eos_token_id(tokenizer),
                eos_token_id=generation_eos_ids(tokenizer),
            )
        raw_response = decode_text(
            tokenizer, out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        raw_response = raw_response.strip().split("\n")[0].strip()

        action_type, action_arg = parse_action(raw_response)
        action_counts[action_type] += 1

        if action_type == "invalid":
            termination = "invalid"
            steps.append(
                TrajectoryStep(
                    task_id=task_id,
                    step_idx=step_idx,
                    strategy=strategy,
                    full_prompt=full_prompt,
                    observation=obs,
                    raw_response=raw_response,
                    action_type=action_type,
                    action_arg=action_arg,
                    next_observation="",
                    reward=0.0,
                    done=True,
                )
            )
            break

        action_str = f"{action_type}[{action_arg}]"
        if action_type == "think":
            next_obs = "OK."
            reward, done = 0.0, False
        else:
            next_obs, reward, done = env.step(task_id, action_str)

        steps.append(
            TrajectoryStep(
                task_id=task_id,
                step_idx=step_idx,
                strategy=strategy,
                full_prompt=full_prompt,
                observation=obs,
                raw_response=raw_response,
                action_type=action_type,
                action_arg=action_arg,
                next_observation=next_obs,
                reward=reward,
                done=done,
            )
        )

        if done:
            termination = "success"
            final_reward = reward
            break

        prompt += f" {action_str}\nObservation: {next_obs}\n\nAction:"
        obs = next_obs

    return steps, EpisodeResult(
        task_id=task_id,
        strategy=strategy,
        steps=len(steps),
        final_reward=final_reward,
        success=termination == "success" and final_reward > 0,
        action_counts=action_counts,
        termination=termination,
    )


def collect_trajectories(
    episodes: int,
    strategy: Strategy,
    out_dir: str,
    webshop_url: str,
    model_name: str,
    max_steps: int,
    max_new_tokens: int,
    context_limit: int,
) -> CollectionStats:
    set_url(webshop_url)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"[INIT] Loading {model_name}...", flush=True)
    model_name, tokenizer, model = load_model_and_tokenizer(model_name)
    device = get_model_device(model)
    num_layers = get_num_layers(model)
    print(f"[INIT] {model_name}, {num_layers} layers, device={device}", flush=True)

    env = WebshopEnv()
    stats = CollectionStats(strategy=strategy)

    for ep in range(episodes):
        task_id = f"fixed_{ep}"
        done_marker = out_path / f"{task_id}_{strategy}.done"

        if done_marker.exists():
            print(f"[SKIP] {task_id} ({strategy})", flush=True)
            continue

        stats.total_episodes += 1
        print(f"\n[EP {ep}] {task_id} ({strategy})", flush=True)

        try:
            steps, result = collect_episode(
                model,
                tokenizer,
                device,
                env,
                task_id,
                strategy,
                max_steps,
                max_new_tokens,
                context_limit,
            )
        except Exception as e:
            print(f"  ERROR: {e}", flush=True)
            continue

        for step in steps:
            step_path = out_path / f"{task_id}_{strategy}_step{step.step_idx}.json"
            atomic_json_dump(asdict(step), step_path)

        result_path = out_path / f"{task_id}_{strategy}_result.json"
        atomic_json_dump(asdict(result), result_path)
        done_marker.write_text("")

        stats.completed_episodes += 1
        stats.total_steps += result.steps
        stats.total_reward += result.final_reward
        if result.success:
            stats.successes += 1
        for k, v in result.action_counts.items():
            stats.action_counts[k] += v
        stats.terminations[result.termination] += 1

        status = "SUCCESS" if result.success else result.termination.upper()
        print(
            f"  {status} | steps={result.steps} reward={result.final_reward:.2f} | {result.action_counts}",
            flush=True,
        )

        cleanup_memory()

    return stats


def save_stats(stats: CollectionStats, out_dir: str):
    path = Path(out_dir) / f"stats_{stats.strategy}.json"
    data = {
        "strategy": stats.strategy,
        "timestamp": datetime.now().isoformat(),
        "total_episodes": stats.total_episodes,
        "completed_episodes": stats.completed_episodes,
        "total_steps": stats.total_steps,
        "successes": stats.successes,
        "success_rate": stats.successes / max(1, stats.completed_episodes),
        "avg_reward": stats.total_reward / max(1, stats.completed_episodes),
        "avg_steps": stats.total_steps / max(1, stats.completed_episodes),
        "action_counts": stats.action_counts,
        "terminations": stats.terminations,
    }
    atomic_json_dump(data, path, indent=2)
    print(
        f"\n[STATS] {stats.strategy}: {stats.successes}/{stats.completed_episodes} success ({data['success_rate']:.1%})"
    )
    print(
        f"        avg_reward={data['avg_reward']:.3f} avg_steps={data['avg_steps']:.1f}"
    )
    print(f"        actions={stats.action_counts}")
    print(f"        terminations={stats.terminations}")


def set_determinism(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--strategy", type=str, default="react", choices=["react", "act_only", "both"]
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument(
        "--out", type=str, default=env_opt_path("COLLECT_OUT") or "trajectories"
    )
    parser.add_argument("--url", type=str, default=DEFAULT_WEBSHOP_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-steps", type=int, default=env_int("MAX_STEPS", 15))
    parser.add_argument(
        "--max-new-tokens", type=int, default=env_int("MAX_NEW_TOKENS", 64)
    )
    parser.add_argument(
        "--context-limit", type=int, default=env_int("CONTEXT_LIMIT", 6400)
    )
    parser.add_argument("--seed", type=int, default=env_int("SEED", 42))
    args = parser.parse_args()
    set_determinism(args.seed)

    strategies: list[Strategy] = (
        ["react", "act_only"] if args.strategy == "both" else [args.strategy]
    )  # type: ignore

    for strategy in strategies:
        print(
            f"\n{'=' * 60}\nCollecting {strategy.upper()} trajectories\n{'=' * 60}",
            flush=True,
        )
        stats = collect_trajectories(
            episodes=args.episodes,
            strategy=strategy,
            out_dir=args.out,
            webshop_url=args.url,
            model_name=args.model,
            max_steps=args.max_steps,
            max_new_tokens=args.max_new_tokens,
            context_limit=args.context_limit,
        )
        save_stats(stats, args.out)


if __name__ == "__main__":
    main()
