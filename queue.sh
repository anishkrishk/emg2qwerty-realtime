#!/bin/bash
# Usage: ./queue.sh            (run inside tmux; reads queue.txt)
# queue.txt: one run per line: RUN_ID [hydra overrides...]   (# = comment)
# Keeps up to MAX runs going at once, starting queued runs as slots free up.
# You can add lines to queue.txt while it runs.
# To stop the VM automatically when everything is done:  touch runs/.shutdown_when_done
MAX=${MAX:-4}; POLL=${POLL:-60}; START_WAIT=${START_WAIT:-90}; IDLE_LIMIT=${IDLE_LIMIT:-10}
mkdir -p runs; touch runs/.started
running() {  # number of training runs currently alive (ignores dataloader worker processes)
  ps -eo pid=,ppid=,args= | grep "[e]mg2qwerty.train" | \
    awk '{pid[$1]=1; par[$1]=$2} END {n=0; for (p in pid) if (!(par[p] in pid)) n++; print n}'
}
next_run() {  # first line of queue.txt whose run ID has not been started yet
  grep -v '^\s*#' queue.txt 2>/dev/null | while read -r id rest; do
    [ -z "$id" ] && continue
    grep -qx "$id" runs/.started || { echo "$id $rest"; break; }
  done
}
idle=0
while true; do
  n=$(running); nxt=$(next_run)
  if [ -n "$nxt" ] && [ "$n" -lt "$MAX" ]; then
    read -r -a args <<< "$nxt"
    echo "$(date '+%H:%M') starting ${args[0]}  ($((n+1)) running)"
    ./launch.sh "${args[@]}" >/dev/null && echo "${args[0]}" >> runs/.started
    idle=0; sleep "$START_WAIT"; continue
  fi
  if [ -z "$nxt" ] && [ "$n" -eq 0 ]; then
    idle=$((idle+1))
    if [ -f runs/.shutdown_when_done ] && [ "$idle" -ge "$IDLE_LIMIT" ]; then
      echo "$(date '+%H:%M') queue empty and nothing running: shutting down the VM"
      rm -f runs/.shutdown_when_done; sudo shutdown -h now; exit 0
    fi
  else
    idle=0
  fi
  sleep "$POLL"
done
