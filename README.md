# ReAct Steering
Steering WebAgents in a ReAct-like manner with SAE Circuits

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Hugging Face Models

Download and authenticate for these gated models:

- https://huggingface.co/google/gemma-3-4b-it
- https://huggingface.co/google/gemma-scope-2-4b-it

Login first:

```bash
huggingface-cli login
```

## Run Everything
Set WebShop URL at `run_all.sh`

```bash
chmod +x run_all.sh
./run_all.sh
```

## Optional Environment Overrides

```bash
WEBSHOP_URL=http://YOUR_SERVER:3000 ./run_all.sh
EPISODES=500 ./run_all.sh
MODEL=gemma4b ./run_all.sh
PYTHON_BIN=python ./run_all.sh
ALPHA_PERCENT=50 ./run_all.sh
ALPHAS=1,-1 ./run_all.sh
MODEL_DTYPE=float32 MODEL_DEVICE=cuda:0 ./run_all.sh
HF_LOCAL_ONLY=1 ./run_all.sh
SAVE_HIDDEN_STATES=1 ./run_all.sh
CHECKPOINT_EVERY=25 ./run_all.sh
SINGLE_TOP_K=3 ./run_all.sh
SINGLE_LATENTS=LAYER_WIDTH_ID,LAYER_WIDTH_ID ./run_all.sh
PRESETS=path,hub,compare_hub,compare_broadcast,compare_path ./run_all.sh
RUN_COLLECT=0 RUN_CIRCUITS=0 RUN_STEERING=1 ./run_all.sh
RUN_ID=my_run ./run_all.sh
```

## Reliability Notes

- Default model dtype is `float32` (`MODEL_DTYPE`) for this branch.
- Collection writes per-step `.pt` files atomically and drops `hidden_states` unless `SAVE_HIDDEN_STATES=1`.
- Circuit discovery writes resumable checkpoints every `CHECKPOINT_EVERY` samples.
- Steering runs one shared `alpha=0` baseline, then resumes nonzero alphas from existing `results.json` files.
- WebShop/Hugging Face outages now fail the run instead of silently producing invalid data.

## Outputs

```text
data/<RUN_ID>/
results/<RUN_ID>/circuits_full/
results/<RUN_ID>/sae_steering/
results/<RUN_ID>/logs/
```
