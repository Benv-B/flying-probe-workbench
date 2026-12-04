#!/usr/bin/env bash
# Control script for the AtomStack laser-head server (run on the Raspberry Pi).
#   ./run.sh start|stop|restart|status|logs
# The server listens on 127.0.0.1:8765 only. Reach it from a PC with an SSH tunnel:
#   ssh -N -L 8765:127.0.0.1:8765 pi-ip
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PY=${PY:-$HOME/flying_probe_vision/.venv/bin/python}
PIDFILE=run/laser.pid
LOG=run/laser.log
export PYTHONUTF8=1
mkdir -p run

is_running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  start)
    if is_running; then echo "already running (pid $(cat $PIDFILE))"; exit 0; fi
    nohup "$PY" -u server.py >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    sleep 2
    if is_running; then
      echo "started (pid $(cat $PIDFILE)). Page on the Pi: http://127.0.0.1:8765/"
    else
      echo "failed to start, last log lines:"; tail -n 15 "$LOG"; rm -f "$PIDFILE"; exit 1
    fi ;;
  stop)
    if ! is_running; then echo "not running"; rm -f "$PIDFILE"; exit 0; fi
    kill "$(cat "$PIDFILE")"
    for _ in $(seq 1 20); do is_running || break; sleep 0.25; done
    is_running && kill -9 "$(cat "$PIDFILE")"
    rm -f "$PIDFILE"; echo "stopped" ;;
  restart) "$0" stop; "$0" start ;;
  status)
    if is_running; then echo "running (pid $(cat $PIDFILE))"; tail -n 2 "$LOG"; else echo "not running"; exit 1; fi ;;
  logs) tail -n 50 -f "$LOG" ;;
  *) echo "usage: $0 start|stop|restart|status|logs"; exit 2 ;;
esac
