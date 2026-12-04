#!/usr/bin/env bash
# Control script for the flying-probe vision console.
#   ./run.sh start|stop|restart|status|logs|list [extra app.py args, e.g. --camera usb --mode 1280x720@60]
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PIDFILE=run/app.pid
LOG=run/app.log
PY=./.venv/bin/python
mkdir -p run snapshots

is_running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }

case "${1:-status}" in
  start)
    shift
    if is_running; then echo "already running (pid $(cat $PIDFILE))"; exit 0; fi
    nohup "$PY" -u app.py "$@" >>"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    for _ in $(seq 1 30); do
      sleep 0.5
      if ! is_running; then echo "failed to start, last log lines:"; tail -n 15 "$LOG"; exit 1; fi
      if curl -fs -o /dev/null http://127.0.0.1:5000/api/state; then
        echo "started (pid $(cat $PIDFILE))"; grep -E '^(Open|Using)' "$LOG" | tail -n 2; exit 0
      fi
    done
    echo "started (pid $(cat $PIDFILE)) but not answering yet; see: ./run.sh logs"; exit 0 ;;
  stop)
    if ! is_running; then echo "not running"; rm -f "$PIDFILE"; exit 0; fi
    kill "$(cat "$PIDFILE")"
    for _ in $(seq 1 20); do is_running || break; sleep 0.25; done
    is_running && kill -9 "$(cat "$PIDFILE")"
    rm -f "$PIDFILE"; echo "stopped" ;;
  restart) "$0" stop; shift; "$0" start "$@" ;;
  status)
    if is_running; then
      echo "running (pid $(cat $PIDFILE))"
      for p in head:api/state global:api/global/state; do
        label=${p%%:*}; url=${p#*:}
        curl -s "http://127.0.0.1:5000/$url" | "$PY" -c \
          "import sys,json;c=json.load(sys.stdin)['camera'];print('$label'.ljust(7),'|',c['name'],str(c['width'])+'x'+str(c['height']),'cam',c['fps_cam'],'fps', ('| ERROR: '+c['error']) if c['error'] else '')" 2>/dev/null
      done
    else echo "not running"; exit 1; fi ;;
  logs) tail -n 50 -f "$LOG" ;;
  list) exec "$PY" app.py --list ;;
  *) echo "usage: $0 start|stop|restart|status|logs|list [app.py args]"; exit 2 ;;
esac
