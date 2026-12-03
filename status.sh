#!/bin/bash
# Shows each run's current epoch and best validation CER so far
for f in runs/R*.log; do
  id=$(basename "$f" .log)
  ep=$(grep -ao 'Epoch [0-9]*' "$f" | tail -1)
  best=$(grep -ao "'val/CER' reached [0-9.]*" "$f" | tail -1 | awk '{print $3}')
  echo "$id   ${ep:-starting}   best val CER: ${best:--}"
done
