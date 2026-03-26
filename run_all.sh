#!/usr/bin/env bash
# Minimal pipeline for Gemma-3-4b-it WebShop agent steering research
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
  --model "$MODEL" \
  --max-steps "$MAX_STEPS" \
  --seed "$SEED"

# Phase 3: Circuit discovery (tracing with circuit-tracer)
# Output: results/circuits/circuit_*.json (global circuit with ranked nodes/edges)
python circuit_discovery.py \
  --trajectories "$TRAJECTORIES_OUT" \
  --out "$CIRCUITS_OUT" \
  --model "$MODEL" \
  --width "$TRANSCODER_WIDTH" \
  --l0 "$TRANSCODER_L0" \
  --samples-per-action "$CIRCUIT_SAMPLES_PER_ACTION" \
  --action-targets "$CIRCUIT_ACTION_TARGETS" \
  --global-top-nodes "$CIRCUIT_GLOBAL_TOP_NODES" \
  --global-top-edges "$CIRCUIT_GLOBAL_TOP_EDGES" \
  --global-top-output-edges "$CIRCUIT_GLOBAL_TOP_OUTPUT_EDGES" \
  --seed "$SEED"

# Phase 4: Causal steering
# Output: results/steering/*/results.json (reward by alpha)
CIRCUIT_FILE=$(ls -t "$CIRCUITS_OUT"/circuit_*.json | head -1)
python causal_steering.py \
  --circuit "$CIRCUIT_FILE" \
  --top-k "$STEER_TOP_K" \
  --alphas "$ALPHAS" \
  --episodes "$EPISODES" \
  --model "$MODEL" \
  --out "$STEER_OUT" \
  --seed "$SEED"

echo "=== Done ==="
