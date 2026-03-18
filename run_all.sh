#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
WEBSHOP_URL="${WEBSHOP_URL:-http://100.97.124.94:3000}"
MODEL="${MODEL:-gemma4b}"
WIDTH="${WIDTH:-65k}"
TOP_N="${TOP_N:-20}"
EDGE_TOP_K="${EDGE_TOP_K:-50}"
VAL_SPLIT="${VAL_SPLIT:-0.3}"
SEED="${SEED:-42}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-64}"
ALPHAS="${ALPHAS:-1,0,-1}"
ALPHA_PERCENT="${ALPHA_PERCENT:-15}"
SINGLE_TOP_K="${SINGLE_TOP_K:-3}"
SINGLE_LATENTS="${SINGLE_LATENTS:-}"
PRESETS="${PRESETS:-path,hub,antagonist,compare_hub,compare_broadcast,compare_path}"
RUN_COLLECT="${RUN_COLLECT:-1}"
RUN_CIRCUITS="${RUN_CIRCUITS:-1}"
RUN_STEERING="${RUN_STEERING:-1}"
RUN_ID="${RUN_ID:-run_$(date +%Y%m%d_%H%M%S)}"
COLLECT_START_EPISODE="${COLLECT_START_EPISODE:-0}"
STEER_START_EPISODE="${STEER_START_EPISODE:-0}"

DATA_ROOT="${DATA_ROOT:-data}"
RESULTS_ROOT="${RESULTS_ROOT:-results}"
DATA_DIR="${DATA_DIR:-${DATA_ROOT}/${RUN_ID}}"
RESULTS_DIR="${RESULTS_DIR:-${RESULTS_ROOT}/${RUN_ID}}"
LOG_DIR="${RESULTS_DIR}/logs"
CIRCUITS_DIR="${RESULTS_DIR}/circuits_full"
STEER_DIR="${RESULTS_DIR}/sae_steering"

read -r -a LAYERS_ARR <<< "${LAYERS:-9 17 22 29}"

mkdir -p "$DATA_DIR" "$LOG_DIR" "$CIRCUITS_DIR" "$STEER_DIR"

if [[ -z "${EPISODES:-}" ]]; then
  EPISODES="$(WEBSHOP_URL="$WEBSHOP_URL" "$PYTHON_BIN" - <<'PY'
import os
import re
import requests

url = os.environ.get("WEBSHOP_URL", "http://100.97.124.94:3000")
last_valid = -1
misses = 0
for i in range(5000):
    try:
        r = requests.get(f"{url}/fixed_{i}", timeout=10)
        ok = r.status_code == 200 and bool(re.search(r"Instruction:\s*<br>", r.text))
    except Exception:
        ok = False
    if ok:
        last_valid = i
        misses = 0
        continue
    if last_valid >= 0:
        misses += 1
        if misses >= 5:
            break
if last_valid < 0:
    raise SystemExit("No valid fixed_* tasks found")
print(last_valid + 1)
PY
  )"
fi

echo "[INIT] EPISODES=${EPISODES} MODEL=${MODEL} URL=${WEBSHOP_URL}"
echo "[INIT] RUN_ID=${RUN_ID}"

if [[ "$WIDTH" != "65k" && -n "$PRESETS" ]]; then
  echo "[ERROR] Built-in feature specs are defined only for WIDTH=65k" >&2
  exit 1
fi

run_step() {
  local name="$1"
  shift
  echo
  echo "======================================================================"
  echo "RUNNING: ${name}"
  echo "======================================================================"
  "$@" 2>&1 | tee "${LOG_DIR}/${name}.log"
}

if [[ "$RUN_COLLECT" == "1" ]]; then
  run_step 01_collect_data \
    "$PYTHON_BIN" collect_data.py \
    --episodes "$EPISODES" \
    --start-episode "$COLLECT_START_EPISODE" \
    --out "$DATA_DIR" \
    --model "$MODEL" \
    --url "$WEBSHOP_URL"
fi

if [[ "$RUN_CIRCUITS" == "1" ]]; then
  if [[ ! -d "$DATA_DIR" ]]; then
    echo "[ERROR] Data directory not found: $DATA_DIR" >&2
    exit 1
  fi
  run_step 02_circuit_discovery \
    "$PYTHON_BIN" sparse_feature_circuits.py \
    --phase all \
    --data "$DATA_DIR" \
    --model "$MODEL" \
    --width "$WIDTH" \
    --layers "${LAYERS_ARR[@]}" \
    --edge-top-k "$EDGE_TOP_K" \
    --top-n "$TOP_N" \
    --val-split "$VAL_SPLIT" \
    --seed "$SEED" \
    --out-dir "$CIRCUITS_DIR"
fi

if [[ "$RUN_STEERING" == "1" && ! -f "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" ]]; then
  echo "[ERROR] Missing node results: ${CIRCUITS_DIR}/nodes_${WIDTH}.pt" >&2
  exit 1
fi

declare -a SINGLE_LATENTS_ARR=()
if [[ -n "$SINGLE_LATENTS" ]]; then
  IFS=',' read -r -a SINGLE_LATENTS_ARR <<< "$SINGLE_LATENTS"
elif [[ "$RUN_STEERING" == "1" ]]; then
  mapfile -t SINGLE_LATENTS_ARR < <(
  WIDTH="$WIDTH" CIRCUITS_DIR="$CIRCUITS_DIR" SINGLE_TOP_K="$SINGLE_TOP_K" "$PYTHON_BIN" - <<'PY'
import os
import torch

width = os.environ["WIDTH"]
path = os.path.join(os.environ["CIRCUITS_DIR"], f"nodes_{width}.pt")
top_k = int(os.environ["SINGLE_TOP_K"])
node_results = torch.load(path, weights_only=False)["node_results"]

candidates = []
for layer, result in node_results.items():
    ie = result["ie_abs_mean"]
    ranked = ie.argsort(descending=True)
    for idx in ranked[:10].tolist():
        candidates.append((ie[idx].item(), f"L{layer}_{width}_{idx}"))

candidates.sort(key=lambda x: x[0], reverse=True)
seen = set()
ordered = []
for _, key in candidates:
    if key in seen:
        continue
    seen.add(key)
    ordered.append(key)
for key in ordered[:top_k]:
    print(key)
PY
  )
fi

if [[ "$RUN_STEERING" == "1" && "${#SINGLE_LATENTS_ARR[@]}" -eq 0 ]]; then
  echo "[ERROR] Failed to extract single latents from ${CIRCUITS_DIR}" >&2
  exit 1
fi

if [[ "$RUN_STEERING" == "1" ]]; then
  echo "[INIT] Single latents: ${SINGLE_LATENTS_ARR[*]}"
fi

if [[ "$RUN_STEERING" == "1" ]]; then
  for latent in "${SINGLE_LATENTS_ARR[@]}"; do
    run_step "steer_${latent}" \
      "$PYTHON_BIN" steer.py \
      --latent "$latent" \
      --episodes "$EPISODES" \
      --start-episode "$STEER_START_EPISODE" \
      --alphas "$ALPHAS" \
      --node-results "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" \
      --alpha-percent "$ALPHA_PERCENT" \
      --seed "$SEED" \
      --model "$MODEL" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out-dir "${STEER_DIR}/single_latents"
  done
fi

declare -a PRESETS_ARR=()
if [[ -n "$PRESETS" ]]; then
  IFS=',' read -r -a PRESETS_ARR <<< "$PRESETS"
fi

feature_spec_for_preset() {
  case "$1" in
    path)
      printf '%s' 'L17_65k_1620,L22_65k_1224,L29_65k_1620'
      ;;
    hub)
      printf '%s' 'L22_65k_109,L22_65k_1224,L22_65k_2255,L22_65k_2379'
      ;;
    antagonist)
      printf '%s' 'L22_65k_2255,L22_65k_2379,L22_65k_109,L22_65k_1886:-100'
      ;;
    compare_hub)
      printf '%s' 'L22_65k_2255'
      ;;
    compare_broadcast)
      printf '%s' 'L17_65k_14814'
      ;;
    compare_path)
      printf '%s' 'L17_65k_1620,L22_65k_1224,L29_65k_1620'
      ;;
    *)
      return 1
      ;;
  esac
}

if [[ "$RUN_STEERING" == "1" ]]; then
  for preset in "${PRESETS_ARR[@]}"; do
    [[ -z "$preset" ]] && continue
    features="$(feature_spec_for_preset "$preset")"
    run_step "steer_${preset}" \
      "$PYTHON_BIN" steer.py \
      --name "$preset" \
      --features "$features" \
      --episodes "$EPISODES" \
      --start-episode "$STEER_START_EPISODE" \
      --alphas "$ALPHAS" \
      --node-results "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" \
      --alpha-percent "$ALPHA_PERCENT" \
      --seed "$SEED" \
      --model "$MODEL" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out-dir "${STEER_DIR}/${preset}"
  done
fi

echo
echo "[DONE]"
echo "Data:    ${DATA_DIR}"
echo "Circuits:${CIRCUITS_DIR}"
echo "Steering:${STEER_DIR}"
echo "Logs:    ${LOG_DIR}"
