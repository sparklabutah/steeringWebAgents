#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

ENV_FILE="${ROOT_DIR}/.env"
if [[ ! -f "$ENV_FILE" ]]; then
  echo "[ERROR] Missing .env at ${ENV_FILE}" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

required_vars=(
  PYTHON_BIN WEBSHOP_URL MODEL MODEL_DTYPE MODEL_DEVICE HF_LOCAL_ONLY
  WIDTH L0 SAE_LAYERS TOP_N EDGE_TOP_K VAL_SPLIT SEED MAX_NEW_TOKENS MAX_STEPS
  ALPHAS ALPHA_PERCENT SINGLE_TOP_K PRESETS RUN_COLLECT RUN_CIRCUITS RUN_STEERING
  COLLECT_MAX_PROBE COLLECT_MISS_LIMIT COLLECT_START_EPISODE STEER_START_EPISODE
  SAVE_HIDDEN_STATES CHECKPOINT_EVERY DATA_ROOT RESULTS_ROOT CIRCUIT_PHASE CACHE_DIR
)
for var in "${required_vars[@]}"; do
  if [[ -z "${!var:-}" ]]; then
    echo "[ERROR] Missing ${var} in .env or environment" >&2
    exit 1
  fi
done

if [[ -z "${RUN_ID:-}" ]]; then
  RUN_ID="run_$(date +%Y%m%d_%H%M%S)"
fi

DATA_DIR="${DATA_ROOT}/${RUN_ID}"
RESULTS_DIR="${RESULTS_ROOT}/${RUN_ID}"
LOG_DIR="${RESULTS_DIR}/logs"
CIRCUITS_DIR="${RESULTS_DIR}/circuits_full"
STEER_DIR="${RESULTS_DIR}/sae_steering"

IFS=',' read -r -a LAYERS_ARR <<< "$SAE_LAYERS"

mkdir -p "$DATA_DIR" "$LOG_DIR" "$CIRCUITS_DIR" "$STEER_DIR"

if [[ -z "${EPISODES:-}" ]]; then
  EPISODES="$(WEBSHOP_URL="$WEBSHOP_URL" COLLECT_MAX_PROBE="$COLLECT_MAX_PROBE" COLLECT_MISS_LIMIT="$COLLECT_MISS_LIMIT" "$PYTHON_BIN" - <<'PY'
import os
import re
import requests

url = os.environ["WEBSHOP_URL"]
max_probe = int(os.environ["COLLECT_MAX_PROBE"])
miss_limit = int(os.environ["COLLECT_MISS_LIMIT"])
last_valid = -1
misses = 0
for i in range(max_probe):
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
        if misses >= miss_limit:
            break
if last_valid < 0:
    raise SystemExit("No valid fixed_* tasks found")
print(last_valid + 1)
PY
  )"
fi

echo "[INIT] EPISODES=${EPISODES} MODEL=${MODEL} URL=${WEBSHOP_URL}"
echo "[INIT] RUN_ID=${RUN_ID}"
echo "[INIT] MODEL_DTYPE=${MODEL_DTYPE} MODEL_DEVICE=${MODEL_DEVICE}"

NONZERO_ALPHAS="$({
  ALPHAS="$ALPHAS" "$PYTHON_BIN" - <<'PY'
import os

vals = []
for raw in os.environ["ALPHAS"].split(","):
    val = raw.strip()
    if not val:
        continue
    if float(val) == 0:
        continue
    vals.append(val)
print(",".join(vals))
PY
})"

echo "[INIT] STEER_ALPHAS=${NONZERO_ALPHAS:-<none>} BASELINE_ALPHA=0"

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
  collect_args=(
    "$PYTHON_BIN" collect_data.py
    --episodes "$EPISODES"
      --start-episode "$COLLECT_START_EPISODE"
      --out "$DATA_DIR"
      --model "$MODEL"
      --max-new-tokens "$MAX_NEW_TOKENS"
      --max-probe "$COLLECT_MAX_PROBE"
      --url "$WEBSHOP_URL"
  )
  if [[ "$SAVE_HIDDEN_STATES" == "1" ]]; then
    collect_args+=(--save-hidden-states)
  fi
  run_step 01_collect_data \
    "${collect_args[@]}"
fi

if [[ "$RUN_CIRCUITS" == "1" ]]; then
  if [[ ! -d "$DATA_DIR" ]]; then
    echo "[ERROR] Data directory not found: $DATA_DIR" >&2
    exit 1
  fi
  if [[ -f "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" && -f "${CIRCUITS_DIR}/edges_${WIDTH}.pt" && -f "${CIRCUITS_DIR}/validation_${WIDTH}.json" ]]; then
    echo "[SKIP] Circuit artifacts already complete: ${CIRCUITS_DIR}"
  else
    run_step 02_circuit_discovery \
      "$PYTHON_BIN" sparse_feature_circuits.py \
      --phase "$CIRCUIT_PHASE" \
      --data "$DATA_DIR" \
      --model "$MODEL" \
      --width "$WIDTH" \
      --l0 "$L0" \
      --cache-dir "$CACHE_DIR" \
      --layers "${LAYERS_ARR[@]}" \
      --edge-top-k "$EDGE_TOP_K" \
      --top-n "$TOP_N" \
      --val-split "$VAL_SPLIT" \
      --seed "$SEED" \
      --checkpoint-every "$CHECKPOINT_EVERY" \
      --out-dir "$CIRCUITS_DIR"
  fi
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
  run_step "steer_baseline_shared" \
    "$PYTHON_BIN" steer.py \
    --name baseline_shared \
    --latent "${SINGLE_LATENTS_ARR[0]}" \
    --episodes "$EPISODES" \
    --start-episode "$STEER_START_EPISODE" \
    --alphas "0" \
    --seed "$SEED" \
    --model "$MODEL" \
    --url "$WEBSHOP_URL" \
    --cache-dir "$CACHE_DIR" \
    --max-steps "$MAX_STEPS" \
    --max-new-tokens "$MAX_NEW_TOKENS" \
    --out-dir "${STEER_DIR}/baseline_shared"
fi

if [[ "$RUN_STEERING" == "1" && -n "$NONZERO_ALPHAS" ]]; then
  for latent in "${SINGLE_LATENTS_ARR[@]}"; do
    run_step "steer_${latent}" \
      "$PYTHON_BIN" steer.py \
      --latent "$latent" \
      --episodes "$EPISODES" \
      --start-episode "$STEER_START_EPISODE" \
      --alphas "$NONZERO_ALPHAS" \
      --node-results "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" \
      --alpha-percent "$ALPHA_PERCENT" \
      --seed "$SEED" \
      --model "$MODEL" \
      --url "$WEBSHOP_URL" \
      --cache-dir "$CACHE_DIR" \
      --max-steps "$MAX_STEPS" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      --out-dir "${STEER_DIR}/single_latents"
  done
fi

declare -a PRESETS_ARR=()
if [[ -n "$PRESETS" ]]; then
  IFS=',' read -r -a PRESETS_ARR <<< "$PRESETS"
fi

feature_spec_for_preset() {
  PRESET_NAME="$1" WIDTH="$WIDTH" CIRCUITS_DIR="$CIRCUITS_DIR" SINGLE_TOP_K="$SINGLE_TOP_K" "$PYTHON_BIN" - <<'PY'
import os
import torch

name = os.environ["PRESET_NAME"]
width = os.environ["WIDTH"]
circuits_dir = os.environ["CIRCUITS_DIR"]

nodes = torch.load(os.path.join(circuits_dir, f"nodes_{width}.pt"), weights_only=False)["node_results"]
edges_payload = torch.load(os.path.join(circuits_dir, f"edges_{width}.pt"), weights_only=False)
edge_means = edges_payload["edge_means"]
top_features = edges_payload["top_features"]
layers = edges_payload["layers"]

singles = []
for layer, result in nodes.items():
    ie = result["ie_abs_mean"]
    ranked = ie.argsort(descending=True)
    for idx in ranked[:10].tolist():
        singles.append((ie[idx].item(), f"L{layer}_{width}_{idx}"))
singles.sort(key=lambda x: x[0], reverse=True)
broadcast = singles[0][1]

best_chain = None
best_chain_score = None
hub_layer = None
hub_scores = None
for i in range(len(layers) - 2):
    la, lb, lc = layers[i], layers[i + 1], layers[i + 2]
    if (la, lb) not in edge_means or (lb, lc) not in edge_means:
        continue
    m1 = edge_means[(la, lb)].abs()
    m2 = edge_means[(lb, lc)].abs()
    in_vals, in_idx = m1.max(dim=0)
    out_vals, out_idx = m2.max(dim=1)
    scores = in_vals + out_vals
    j = int(scores.argmax().item())
    score = float(scores[j].item())
    if best_chain_score is None or score > best_chain_score:
        a = int(top_features[la][int(in_idx[j].item())].item())
        b = int(top_features[lb][j].item())
        c = int(top_features[lc][int(out_idx[j].item())].item())
        best_chain = [f"L{la}_{width}_{a}", f"L{lb}_{width}_{b}", f"L{lc}_{width}_{c}"]
        best_chain_score = score
        hub_layer = lb
        hub_scores = scores

if best_chain is None:
    raise SystemExit("Could not derive path circuit from edges")

hub_rank = hub_scores.argsort(descending=True)
hub_features = [f"L{hub_layer}_{width}_{int(top_features[hub_layer][int(i.item())].item())}" for i in hub_rank[:4]]

ie_mean = nodes[hub_layer]["ie_mean"]
ranked = nodes[hub_layer]["ranked"].tolist()
think_feats = [f"L{hub_layer}_{width}_{idx}" for idx in ranked if float(ie_mean[idx].item()) > 0][:3]
act_feat = next((f"L{hub_layer}_{width}_{idx}:-1" for idx in ranked if float(ie_mean[idx].item()) < 0), None)

specs = {
    "path": ",".join(best_chain),
    "hub": ",".join(hub_features),
    "antagonist": ",".join(think_feats + ([act_feat] if act_feat else [])),
    "compare_hub": hub_features[0],
    "compare_broadcast": broadcast,
    "compare_path": ",".join(best_chain),
}

if name not in specs:
    raise SystemExit(f"Unknown preset: {name}")
print(specs[name])
PY
}

if [[ "$RUN_STEERING" == "1" && -n "$NONZERO_ALPHAS" ]]; then
  for preset in "${PRESETS_ARR[@]}"; do
    [[ -z "$preset" ]] && continue
    features="$(feature_spec_for_preset "$preset")"
    run_step "steer_${preset}" \
      "$PYTHON_BIN" steer.py \
      --name "$preset" \
      --features "$features" \
      --episodes "$EPISODES" \
      --start-episode "$STEER_START_EPISODE" \
      --alphas "$NONZERO_ALPHAS" \
      --node-results "${CIRCUITS_DIR}/nodes_${WIDTH}.pt" \
      --alpha-percent "$ALPHA_PERCENT" \
      --seed "$SEED" \
      --model "$MODEL" \
      --url "$WEBSHOP_URL" \
      --cache-dir "$CACHE_DIR" \
      --max-steps "$MAX_STEPS" \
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
