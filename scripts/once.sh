# Run a command once as a service: never again after it starts, then sleep so the service stays idle.
# usage: once.sh NAME COMMAND...
N=$1; shift
[ -f /tmp/once_$N.started ] && exec sleep infinity
touch /tmp/once_$N.started
. /tmp/venv/bin/activate
cd /home/user/workspace/repo
"$@" > /tmp/once_$N.log 2>&1
echo "exit $? at $(date -u +%T)" > /tmp/once_$N.finished
exec sleep infinity
