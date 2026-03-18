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
Set runtime values in `.env`, then run the pipeline.

```bash
chmod +x run_all.sh
./run_all.sh
```

## Config

```bash
WEBSHOP_URL=<webshop url>
EPISODES=<blank for auto-detect>
MODEL=<model alias or hf id>
ALPHA_PERCENT=<percent>
ALPHAS=<comma-separated sweep>
SAE_LAYERS=<comma-separated layers>
```

- `.env` is the runtime source of truth for WebShop URL, episode count, model/device, steering sweep, circuit settings, and output roots.
- `EPISODES=` blank keeps auto-detection in `run_all.sh` and `collect_data.py`.
- Shell environment variables still override `.env` for one-off runs.

## Reliability Notes

- Model dtype follows `MODEL_DTYPE` from `.env`.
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
