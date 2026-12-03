#!/bin/bash
# Usage: ./launch.sh RUN_ID [extra hydra overrides...]
# Starts one training run in its own tmux window; output also saved to runs/RUN_ID.log
ID=$1; shift
mkdir -p runs
tmux new-window -d -c "$PWD" -n "$ID" bash -c \
  'source .venv/bin/activate; ID=$1; shift; python -m emg2qwerty.train user=single_user hydra.run.dir=runs/$ID "$@" 2>&1 | tee runs/$ID.log; exec bash' \
  _ "$ID" "$@"
echo "Started $ID in tmux window '$ID'"
