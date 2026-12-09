#!/usr/bin/env bash
set -uo pipefail
cd /root/autodl-tmp/ai-infra
while [ ! -f logs/adaserve/build.exitcode ]; do sleep 5; done
if [ "$(cat logs/adaserve/build.exitcode)" != 0 ]; then
  echo 'Native build failed; calibration not attempted.' > logs/adaserve/calibration.log
  echo 125 > logs/adaserve/calibration.exitcode
  exit 125
fi
bash results/adaserve/run_smoke.sh calibration /nonexistent/bootstrap.json > logs/adaserve/calibration.log 2>&1
result=$?
echo "$result" > logs/adaserve/calibration.exitcode
exit "$result"
