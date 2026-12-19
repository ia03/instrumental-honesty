# Usage: after.sh WAIT_ONCE_NAME SCRIPT...   wait for /tmp/once_WAIT.finished, then run each script in turn.
w=$1; shift
while [ ! -f /tmp/once_$w.finished ]; do sleep 30; done
for s in "$@"; do bash $s; done
