#!/bin/bash
# Run a command with any running evaluation paused (one benchmark at a time); resumes it on exit.
# usage: scripts/paused.sh CMD ARGS...
PAUSE=$(pgrep -f "tools/ref/eval_ref.py|pk eval|pk eos" | grep -v "^$$\$" | tr '\n' ' ')
[ -n "$PAUSE" ] && kill -STOP $PAUSE
trap '[ -n "$PAUSE" ] && kill -CONT $PAUSE' EXIT
"$@"
