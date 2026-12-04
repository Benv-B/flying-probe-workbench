#!/usr/bin/env bash
# One entry for the existing motion and two-camera services. Never homes or moves.
set -u
task_dir=$(dirname "$(readlink -f "$0")")
motion_dir=$(dirname "$task_dir")/laser_control
case "${1:-status}" in
  start)
    "$motion_dir/run.sh" start || exit $?
    "$task_dir/run.sh" start || exit $?
    echo 'Workbench: http://10.10.103.50:5000/'
    ;;
  status)
    "$motion_dir/run.sh" status
    motion_result=$?
    "$task_dir/run.sh" status
    vision_result=$?
    [ "$motion_result" -eq 0 ] && [ "$vision_result" -eq 0 ]
    ;;
  *) echo 'usage: run_workbench.sh start|status'; exit 2 ;;
esac
