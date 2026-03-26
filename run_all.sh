#!/usr/bin/env bash
# Minimal pipeline for Gemma-3-4b-it WebShop agent steering research
# Keep phase ordering and shared hyperparameters fixed within an experiment suite so
# react and act_only differ only in the intended condition, not pipeline drift.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

source .env

echo "=== Pipeline: ${MODEL} ==="

# Phase 1: Collect trajectories
# Output: trajectories/*.json (per-step records with prompts, actions, observations)
python data_collection.py \
  --strategy both \
  --episodes "$EPISODES" \
  --out "$TRAJECTORIES_OUT" \
  --url "$WEBSHOP_URL" \
  --model "$MODEL" \
  --max-steps "$MAX_STEPS" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --context-limit "$CONTEXT_LIMIT" \
  --seed "$SEED"

# Phase 2: Circuit discovery (trace separate circuits per strategy)
# Output: results/circuits/circuit_react_*.json and circuit_act_only_*.json
for STRATEGY in react act_only; do
  if [ "$STRATEGY" = "react" ]; then
    ACTION_TARGETS="$CIRCUIT_ACTION_TARGETS_REACT"
  else
    ACTION_TARGETS="$CIRCUIT_ACTION_TARGETS_ACT_ONLY"
  fi
  python circuit_discovery.py \
    --trajectories "$TRAJECTORIES_OUT" \
    --out "$CIRCUITS_OUT" \
    --model "$MODEL" \
    --strategy "$STRATEGY" \
    --width "$TRANSCODER_WIDTH" \
    --l0 "$TRANSCODER_L0" \
    --samples-per-action "$CIRCUIT_SAMPLES_PER_ACTION" \
    --action-targets "$ACTION_TARGETS" \
    --global-top-nodes "$CIRCUIT_GLOBAL_TOP_NODES" \
    --global-top-edges "$CIRCUIT_GLOBAL_TOP_EDGES" \
    --global-top-output-edges "$CIRCUIT_GLOBAL_TOP_OUTPUT_EDGES" \
    --seed "$SEED"
done

# Phase 3: Causal steering
# Output: results/steering/*/results.json (reward by alpha, per strategy circuit)
for STRATEGY in react act_only; do
  CIRCUIT_FILE="$CIRCUITS_OUT/circuit_${STRATEGY}_${TRANSCODER_WIDTH}.json"
  python causal_steering.py \
    --circuit "$CIRCUIT_FILE" \
    --top-k "$STEER_TOP_K" \
    --alphas "$ALPHAS" \
    --episodes "$EPISODES" \
    --strategy "$STRATEGY" \
    --model "$MODEL" \
    --width "$TRANSCODER_WIDTH" \
    --l0 "$TRANSCODER_L0" \
    --max-steps "$MAX_STEPS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --context-limit "$CONTEXT_LIMIT" \
    --url "$WEBSHOP_URL" \
    --out "$STEER_OUT/${STRATEGY}" \
    --seed "$SEED"
done

echo "=== Done ==="
