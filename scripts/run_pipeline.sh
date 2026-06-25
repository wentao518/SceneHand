#!/bin/bash
# Usage: bash scripts/run_pipeline.sh [--entrypoint script.py] <script args>
set -e

export MANO_MODEL_PATH=/home/wt/anaconda3/envs/NavRL/lib/python3.10/site-packages/wilor_mini/pretrained_models

entrypoint=scripts/run_inference_20.py
if [[ "${1:-}" == "--entrypoint" ]]; then
    entrypoint="$2"
    shift 2
fi

env -u ALL_PROXY -u all_proxy \
    /home/wt/anaconda3/envs/NavRL/bin/python3.10 \
    scripts/run_with_env.py "$entrypoint" "$@"
